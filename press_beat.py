"""DRAFT: labels for P(beating the press). For every frame in which a player of the
team in possession has the ball in his own half, does his team beat the press within
the next two actions, on the ground?

The label (beat = 1), at frame t with carrier c of team T (positions flipped so T
attacks +x):
  pressing unit  the opponents within UNIT_MARGIN_M of halfway or deeper into T's half
                 at frame t, except the goalkeeper and the back line (within
                 BACK_LINE_M of their deepest outfield player: in a high block the back
                 line pushes up to halfway, and getting past it is beating the defence,
                 not the press), followed by id from then on. No unit (the opponent is
                 not pressing in T's half): no label.
  actions        1: the rest of c's possession (a carry counts);
                 2: the next possession, if c's ended in a ground pass to a teammate;
                 and the reception that ends action 2, if it was a ground pass too.
                 Possessions are SkillCorner `player_possession` events. A high pass
                 (`high_pass`, or no `high_pass` and a long `pass_range`), a non-pass
                 ending, a restart or an opponent's possession ends the window.
  control        a receiving possession counts only if it is not lost within
                 CONTROL_S of its start (the ball-loss rules of pass_gnn.load_passes).
  beaten         at some frame in the window, the player on the ball (under control)
                 is, against the unit's positions at that frame:
                   through  goal-side of the unit's convex hull: x beyond the hull's
                            back edge at his y
                   around   the same, wide of the hull: x beyond the back edge at the
                            hull's nearest y
                   pocket   inside the hull, no opponent within POCKET_M, and no
                            deeper than c was at t (not a pass backwards)
                 and he can play on (onward): an accessible forward or sideways pass
                 (a teammate at most OUTLET_BACK_M behind him, or further back but inside
                 the unit's hull, and OUTLET_MAX_M away, the
                 lane clear by OUTLET_LANE_M, the teammate OUTLET_OPEN_M free), or space
                 to run (no opponent within RUN_CLEAR_M in a RUN_CONE_DEG cone ahead, none
                 within RUN_TIGHT_M). Getting there without either is not a beat
                 (beyond_no_options records it); the reception ending action 2 is checked
                 over its first RECEPTION_S, so a player who turns into space counts.
                   past     with fewer than 3 unit players (no hull): goal-side of
                            the deepest of them
Frames where c himself is already beaten at t are not labelled (already_beaten).
Settled press: when his team's spell on the ball started (a turnover in open play; spells
from restarts are left out), the opponents should be goal-side of the ball. gap1, gap2,
gap3: how far the 1st, 2nd and 3rd most advanced opponent was in front of the ball then
(m towards the team's own goal; negative = goal-side of it). settled: at most
START_MAX_AHEAD opponents more than START_TOL_M in front (gap_{START_MAX_AHEAD+1} <=
START_TOL_M). beat is computed for every frame; models and summaries use settled frames.
For reference each row also has lost (the ball is lost within the two actions) and
went_long (one of the two actions ends in a high pass).

Check against SkillCorner: for own-half possessions that end in a pass, the label 0.5 s
before the release against SkillCorner's line breaks of that pass (first_line_break,
furthest_line_break and its type, through / around).

Every match is labelled (the pose matches too; the model will leave them out).
Outputs (outputs/press_beat/): press_beat_labels.parquet (one row per carrier frame),
press_beat_vs_skillcorner.csv.

    python press_beat.py
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import polars as pl

from tracking_gnn import gnn_common as common
from tracking_gnn import pass_gnn as pg

OUT_DIR = Path(__file__).resolve().parent / "outputs" / "press_beat"
FPS = common.FPS
UNIT_MARGIN_M = 2.0         # opponents this far past halfway (or deeper in T's half) press
BACK_LINE_M = 6.0           # opponents this close to their deepest outfield player are the back line
POCKET_M = 5.0             # a spot inside the hull with no opponent this close is a pocket
CONTROL_S = 1.0             # a reception lost this soon is not control
START_TOL_M = 2.0           # settled: an opponent this far in front of the ball still counts as behind it
START_MAX_AHEAD = 1         # ... and this many may be further in front
OUTLET_BACK_M = 2.0         # an onward pass may go at most this far backwards (forward or sideways)
OUTLET_MAX_M = 35.0         # ... and at most this far
OUTLET_LANE_M = 3.0         # ... through a lane this clear (_lane_clear)
LANE_TRIM_M = 2.0           # the lane is the pass minus this much at each end
OUTLET_OPEN_M = 3.0         # ... to a teammate with no opponent this close
RUN_CONE_DEG = 60.0         # space to run: no opponent within RUN_CLEAR_M in this cone ahead of him
RUN_CLEAR_M = 7.0
RUN_TIGHT_M = 3.0           # ... and none this close in any direction
RECEPTION_S = 1.0           # the reception ending action 2 is checked over its first second
CHECK_LAG = 5               # SkillCorner comparison: label this many frames before release


# --- possessions ----------------------------------------------------------------------
def load_possessions(match_dir: Path) -> pl.DataFrame:
    """Player possessions of one match in order, with what the window needs: lost (the
    ball-loss rules), lost_fast (lost within CONTROL_S), ground_pass, the set-piece rule
    of pass_gnn.load_passes and the attacking direction."""
    match_id = int(match_dir.name)
    ev = pl.read_csv(match_dir / f"{match_id}_dynamic_events.csv", infer_schema_length=100_000)
    pp = ev.filter(pl.col("event_type") == "player_possession").sort("frame_start")
    restart = pl.col("game_interruption_before").is_not_null()
    new_spell = (pl.col("team_id") != pl.col("team_id").shift(1).over("period")).fill_null(True) | restart
    pp = (pp.with_columns(spell=new_spell.cast(pl.Int32).cum_sum().over("period"))
            .with_columns(from_set_piece=(restart | (pl.col("spell") == 1)).first().over("period", "spell")))
    lost = ((pl.col("team_id").shift(-1).over("period") != pl.col("team_id")).fill_null(True)
            | pl.col("game_interruption_after").is_in(pg.OUT_OF_PLAY).fill_null(False)
            | (pl.col("end_type") == "possession_loss"))
    high = pl.col("high_pass").fill_null(pl.col("pass_range") == "long").fill_null(True)
    return (pp.with_columns(lost=lost)
            .with_columns(lost_fast=pl.col("lost") & ((pl.col("frame_end") - pl.col("frame_start")) <= CONTROL_S * FPS),
                          ground_pass=(pl.col("end_type") == "pass") & ~high,
                          high_pass_end=(pl.col("end_type") == "pass") & high,
                          interrupted=pl.col("game_interruption_after").is_not_null(),
                          flip=pl.col("attacking_side") == "right_to_left")
            .select(pl.lit(match_id).alias("match_id"), "event_id", "period", "frame_start", "frame_end",
                    "player_id", "team_id", "end_type", "lost", "lost_fast", "ground_pass", "high_pass_end",
                    "interrupted", "spell", "from_set_piece", "flip", "first_line_break", "furthest_line_break",
                    "furthest_line_break_type"))


def read_all_frames(path) -> dict:
    """{frame: {player_id: (x, y)}} for every frame with players."""
    out = {}
    with open(path) as fh:
        for line in fh:
            d = json.loads(line)
            if d["player_data"]:
                out[d["frame"]] = {p["player_id"]: (p["x"], p["y"]) for p in d["player_data"]}
    return out


# --- geometry -------------------------------------------------------------------------
def convex_hull(points):
    """Vertices of the convex hull (monotone chain), or None if fewer than 3 or collinear."""
    pts = sorted(set(points))
    if len(pts) < 3:
        return None
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    return hull if len(hull) >= 3 else None


def hull_span(hull, y):
    """(x_min, x_max) of the hull along the horizontal line at y (y inside its range)."""
    xs = []
    for (ax, ay), (bx, by) in zip(hull, hull[1:] + hull[:1]):
        if min(ay, by) <= y <= max(ay, by):
            xs += [ax, bx] if ay == by else [ax + (y - ay) * (bx - ax) / (by - ay)]
    return min(xs), max(xs)


def classify(spot, unit_xy, opp_xy):
    """('through' | 'around' | 'past', None) if `spot` is goal-side of the unit,
    (None, 'pocket') if it is in a free pocket inside the hull, else (None, None)."""
    hull = convex_hull(unit_xy)
    x, y = spot
    if hull is None:
        return ("past", None) if x > max(u[0] for u in unit_xy) else (None, None)
    ys = [v[1] for v in hull]
    lo, hi = min(ys), max(ys)
    x_min, x_max = hull_span(hull, min(max(y, lo), hi))
    if x > x_max:
        return ("through" if lo <= y <= hi else "around"), None
    if lo <= y <= hi and x >= x_min and all(math.hypot(ox - x, oy - y) > POCKET_M for ox, oy in opp_xy):
        return None, "pocket"
    return None, None


def pressing_unit(fr, s, team, team_of, keepers):
    """Sorted ids of the pressing unit in tracking frame `fr` ({player: (x, y)}, raw
    coordinates; s = -1 flips them so `team` attacks +x): opponents within UNIT_MARGIN_M
    of halfway or deeper into team's half, minus the goalkeeper and the back line."""
    outfield = {p: s * x for p, (x, _) in fr.items() if team_of.get(p) not in (None, team) and p not in keepers}
    back = max(outfield.values(), default=0.0) - BACK_LINE_M
    return tuple(sorted(p for p, x in outfield.items() if x < min(UNIT_MARGIN_M, back)))


def in_hull(hull, p):
    """True if p is inside the convex hull (vertices from convex_hull)."""
    if hull is None:
        return False
    ys = [v[1] for v in hull]
    if not min(ys) <= p[1] <= max(ys):
        return False
    x_min, x_max = hull_span(hull, p[1])
    return x_min <= p[0] <= x_max


def _segment_distance(p, a, b):
    """Distance from point p to the segment a -> b."""
    (px, py), (ax, ay), (bx, by) = p, a, b
    dx, dy = bx - ax, by - ay
    t = 0.0 if dx == dy == 0 else min(1.0, max(0.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - ax - t * dx, py - ay - t * dy)


def _lane_clear(passer, mate, opp_xy):
    """Whether every opponent is at least OUTLET_LANE_M from the pass passer -> mate,
    trimmed by LANE_TRIM_M at each end (just its midpoint if too short to trim)."""
    d = math.hypot(mate[0] - passer[0], mate[1] - passer[1])
    if d <= 2 * LANE_TRIM_M:
        a = b = ((passer[0] + mate[0]) / 2, (passer[1] + mate[1]) / 2)
    else:
        k = LANE_TRIM_M / d
        a = (passer[0] + k * (mate[0] - passer[0]), passer[1] + k * (mate[1] - passer[1]))
        b = (mate[0] - k * (mate[0] - passer[0]), mate[1] - k * (mate[1] - passer[1]))
    return all(_segment_distance(o, a, b) >= OUTLET_LANE_M for o in opp_xy)


def onward(spot, mates_xy, opp_xy, unit_xy=()):
    """How the player at `spot` can play on: 'pass' (an accessible forward or sideways
    pass, or a backward one to a teammate inside the unit's hull), 'run' (space to run
    into ahead of him), 'both' or None."""
    x, y = spot
    hull = convex_hull(list(unit_xy))
    run = True
    for ox, oy in opp_xy:
        d = math.hypot(ox - x, oy - y)
        if d <= RUN_TIGHT_M or (d <= RUN_CLEAR_M and ox > x
                                and math.degrees(math.atan2(abs(oy - y), ox - x)) <= RUN_CONE_DEG):
            run = False
            break
    passing = any((mx >= x - OUTLET_BACK_M or in_hull(hull, (mx, my))) and 0 < math.hypot(mx - x, my - y) <= OUTLET_MAX_M
                  and _lane_clear(spot, (mx, my), opp_xy)
                  and all(math.hypot(ox - mx, oy - my) >= OUTLET_OPEN_M for ox, oy in opp_xy) for mx, my in mates_xy)
    return "both" if run and passing else "run" if run else "pass" if passing else None


# --- labels ---------------------------------------------------------------------------
def label_match(match_dir: Path) -> pl.DataFrame:
    match_id = int(match_dir.name)
    meta = json.loads((match_dir / f"{match_id}_match.json").read_text())
    team_of = {p["id"]: p["team_id"] for p in meta["players"]}
    keepers = {p["id"] for p in meta["players"] if p["player_role"]["acronym"] == "GK"}
    pp = load_possessions(match_dir)
    frames = read_all_frames(match_dir / f"{match_id}_tracking_extrapolated.jsonl")
    poss = pp.to_dicts()
    cache = {}

    def state(unit, g, player, s):
        """classify() for `player` at frame g against the unit ids `unit`, plus onward()
        when he is goal-side of it or in a pocket."""
        key = (unit, g, player)
        if key not in cache:
            fr = frames.get(g)
            if not fr or player not in fr:
                cache[key] = None
            else:
                pos = lambda p: (s * fr[p][0], s * fr[p][1])
                unit_xy = [pos(u) for u in unit if u in fr]
                opp = [pos(p) for p in fr if team_of.get(p) not in (None, team_of[player])]
                st = classify(pos(player), unit_xy, opp) if unit_xy else None
                if st and (st[0] or st[1]):
                    mates = [pos(p) for p in fr if team_of.get(p) == team_of[player] and p != player]
                    st = st + (onward(pos(player), mates, opp, unit_xy),)
                elif st:
                    st = st + (None,)
                cache[key] = st
        return cache[key]

    # how far the three most advanced opponents are in front of the ball (towards the team's
    # own goal) when its spell on the ball starts
    gaps_at_start = {}
    for r in poss:
        key = (r["period"], r["spell"])
        if key in gaps_at_start:
            continue
        fr, s = frames.get(r["frame_start"]), (-1.0 if r["flip"] else 1.0)
        gaps_at_start[key] = ([None] * 3 if not fr or r["player_id"] not in fr else
                              (sorted((s * fr[r["player_id"]][0] - s * x for p, (x, _) in fr.items()
                                       if team_of.get(p) not in (None, r["team_id"])), reverse=True) + [-99.0] * 3)[:3])

    rows = []
    for i, r in enumerate(poss):
        if r["from_set_piece"]:
            continue
        gaps = gaps_at_start[(r["period"], r["spell"])]
        settled = gaps[START_MAX_AHEAD] is not None and gaps[START_MAX_AHEAD] <= START_TOL_M
        s, team, c = (-1.0 if r["flip"] else 1.0), r["team_id"], r["player_id"]
        # the window after action 1: (possession, frames to check) for action 2 and its reception
        later, route_ok = [], r["ground_pass"] and not r["interrupted"]
        for k in (1, 2):
            if not route_ok or i + k >= len(poss):
                break
            n = poss[i + k]
            if n["period"] != r["period"] or n["team_id"] != team or n["lost_fast"]:
                break
            later.append((n, range(n["frame_start"], n["frame_end"] + 1) if k == 1 else
                          range(n["frame_start"], min(n["frame_end"], n["frame_start"] + round(RECEPTION_S * FPS)) + 1)))
            route_ok = n["ground_pass"] and not n["interrupted"]
        lost = r["lost"] or (len(later) >= 1 and later[0][0]["lost"])
        nxt = poss[i + 1] if i + 1 < len(poss) and poss[i + 1]["team_id"] == team else None
        went_long = r["high_pass_end"] or (nxt is not None and r["ground_pass"] and nxt["high_pass_end"])
        for t in range(r["frame_start"], r["frame_end"] + 1):
            fr = frames.get(t)
            if not fr or c not in fr:
                continue
            cx, cy = s * fr[c][0], s * fr[c][1]
            if cx > 0:                                       # own half only
                continue
            unit = pressing_unit(fr, s, team, team_of, keepers)
            row = dict(match_id=match_id, event_id=r["event_id"], period=r["period"], frame=t, carrier=c,
                       team_id=team, x=cx, y=cy, n_unit=len(unit), lost=lost, went_long=went_long,
                       gap1=gaps[0], gap2=gaps[1], gap3=gaps[2],
                       settled=settled, already_beaten=False, beat=None, how=None, onward=None,
                       beat_action=None, beat_frame=None, beyond_no_options=False)
            if unit:
                now = state(unit, t, c, s)
                if now is None:
                    continue
                if (now[0] or now[1]) and now[2]:
                    row["already_beaten"] = True
                else:
                    row["beat"] = 0
                    checks = [(1, c, range(t + 1, r["frame_end"] + 1))] + \
                             [(2 + j, n["player_id"], fs) for j, (n, fs) in enumerate(later)]
                    for action, player, fs in checks:
                        for g in fs:
                            st = state(unit, g, player, s)
                            if st is None:
                                continue
                            gx = s * frames[g][player][0]
                            how = st[0] or ("pocket" if st[1] and gx >= cx else None)
                            if how and st[2]:
                                row.update(beat=1, how=how, onward=st[2], beat_action=min(action, 2), beat_frame=g)
                                break
                            if how:
                                row["beyond_no_options"] = True
                        if row["beat"]:
                            break
            rows.append(row)
    return pl.DataFrame(rows, schema_overrides=dict(beat=pl.Int8, how=pl.String, onward=pl.String, beat_action=pl.Int8, gap1=pl.Float64, gap2=pl.Float64, gap3=pl.Float64,
                                                    beat_frame=pl.Int64)), pp


def compare_skillcorner(labels: pl.DataFrame, pp: pl.DataFrame) -> pl.DataFrame:
    """Own-half possessions ending in a pass: our label CHECK_LAG frames before the
    release next to SkillCorner's line breaks of that pass."""
    at = (pp.filter(pl.col("end_type") == "pass", ~pl.col("from_set_piece"))
          .select("match_id", "event_id", "first_line_break", "furthest_line_break", "furthest_line_break_type",
                  "high_pass_end", frame=pl.col("frame_end") - CHECK_LAG))
    return at.join(labels, on=["match_id", "event_id", "frame"], how="inner")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    labels, pps = [], []
    for d in sorted(common.DATA_DIR.iterdir()):
        if not d.is_dir():
            continue
        t0 = time.time()
        lab, pp = label_match(d)
        labels.append(lab)
        pps.append(pp)
        print(f"{d.name}: {lab.height} carrier frames, {time.time() - t0:.0f} s", flush=True)
    labels = pl.concat(labels)
    pp = pl.concat(pps, how="diagonal_relaxed")
    labels.write_parquet(OUT_DIR / "press_beat_labels.parquet")

    lab = labels.filter(pl.col("beat").is_not_null(), pl.col("settled"))
    print(f"\n{labels.height} own-half carrier frames; not settled {(~labels['settled']).sum()}, no unit {(labels['n_unit'] == 0).sum()}, "
          f"already beaten {labels['already_beaten'].sum()}, labelled {lab.height}")
    print(f"beat {lab['beat'].mean():.1%}, lost {lab['lost'].mean():.1%}, went long {lab['went_long'].mean():.1%}")
    print(lab.group_by("how").agg(pl.len(), pl.col("beat_action").mean().alias("mean_action")).sort("len"))
    print(lab.group_by("onward").agg(pl.len()).sort("len"))
    print(f"not beaten but got goal-side / into a pocket without options: "
          f"{lab.filter(pl.col('beat') == 0)['beyond_no_options'].mean():.1%} of the unbeaten frames")
    print(lab.group_by(x_zone=(pl.col("x") // 10 * 10).clip(-50, -10)).agg(
        pl.len(), n_unit=pl.col("n_unit").mean(), beat=pl.col("beat").mean(), lost=pl.col("lost").mean(),
        went_long=pl.col("went_long").mean()).sort("x_zone"))
    print(lab.group_by(n_unit=pl.col("n_unit").clip(0, 7)).agg(pl.len(), beat=pl.col("beat").mean(),
                                                                  lost=pl.col("lost").mean()).sort("n_unit"))
    cmp = compare_skillcorner(labels, pp)
    cmp.write_csv(OUT_DIR / "press_beat_vs_skillcorner.csv")
    c = cmp.filter(pl.col("beat").is_not_null(), pl.col("settled"), pl.col("first_line_break").is_not_null())
    print(f"\nagainst SkillCorner, {c.height} own-half passes with both labels:")
    print(c.group_by("beat", "first_line_break").agg(pl.len()).sort("beat", "first_line_break"))
    print("ground passes only:")
    print(c.filter(~pl.col("high_pass_end")).group_by("beat", "first_line_break").agg(pl.len())
          .sort("beat", "first_line_break"))
    print(c.group_by("furthest_line_break", "furthest_line_break_type")
          .agg(pl.len(), beat=pl.col("beat").mean()).sort("furthest_line_break", "furthest_line_break_type"))


if __name__ == "__main__":
    main()
