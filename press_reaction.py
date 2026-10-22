"""DRAFT: let the press react during the first pass of a two-pass route to beat it.

P(beat) (the notebook's beat_at) counts one pass to a target, or two passes where the
second goes to a target, with everyone frozen at frame t for the second pass and the
routes capped at TWO_PASS_MAX_M of ball travel. Here the second pass is scored in the
state the first pass leads to, after its flight time T: the players move, the targets
(and the unit's hull) are recomputed, and the cap is dropped.

Flight time      T(d) = a + d / v, fitted on the real passes below (d: passer to receiver
                 at the snapshot, 0.5 s before the possession ends, as in pass_gnn).
How players move during T (the reaction models):
  frozen     nobody moves (the current P(beat), with and without the 30 m cap)
  velocity   everyone carries on at his current velocity
  learned    each player's displacement predicted from his position and velocity
             relative to the passer and the receiver, T, his role (defender, in the
             unit, receiver, passer, goalkeeper): gradient boosting fitted on real passes
             (cross-fitted over N_FOLDS folds of whole matches, so no match is scored
             with a model fitted on it), mirrored left/right
  pc         the defenders minimise the team in possession's pitch control around the
             receiver: each outfield defender keeps running for REACTION_S, then can be
             anywhere within REACH_SPEED x (T - REACTION_S) of that point (REACH_SPEED: the
             REACH_Q quantile of how far real defenders get from it); coordinate descent
             over CANDIDATES spots per defender, SWEEPS sweeps. Attackers and the
             goalkeeper move as in `learned`. Pitch control: time to reach a cell =
             REACTION_S + distance / PC_SPEED from where the player is (standing), P(team in
             possession controls it) = logistic in the difference of the two teams' best
             times (scale PC_SIGMA), over CELL_M cells within PC_RADIUS_M of the receiver.
             Every cell counts the same, so the defenders collapse on the receiver and
             leave the space behind them (more targets, a higher P(beat)).
  pc_value   the same over the whole pitch, each cell weighted by how far up the pitch
             it is (0 at the team in possession's goal line, 1 at the opponent's)
  pc_hull    the outfield defenders (unit and back line together) minimise the area of
             their own convex hull, at their new positions, that the team in possession
             controls: compressing the hull counts, within the reach limits
Velocities in a moved state (for the pass GNN) are displacement / T.

1. Validation on real passes: completed ground passes in the own half against a pressing
   unit, with the receiver tracked when he receives it: error of each model's positions
   at the reception against the tracking (defenders within 30 m of the receiver, and the
   unit), and the pitch control the defenders actually conceded (near the receiver, and
   value-weighted over the pitch, and inside the outfield defenders' hull: its area and
   the part of it the team in possession controls) next to the pc models'.
2. P(beat) under each model against the press_beat labels (settled frames), on the two
   pose matches (which the pass GNN has not seen; every STRIDE_HELD_OUT-th frame) and on
   the 18 others (every STRIDE_TRAIN-th), with possession-bootstrapped intervals for each
   model minus the current one (frozen, 30 m cap).

Outputs (outputs/press_reaction/): press_reaction_validation.csv, press_reaction_scores.csv,
press_reaction_preds.parquet.

    python press_reaction.py           (python press_reaction.py smoke: 4 matches, few frames)
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import log_loss, roc_auc_score

import pass_gnn as pg
import press_beat as pb

OUT_DIR = Path(__file__).resolve().parent / "outputs" / "press_reaction"
N_FOLDS = 6
T_MIN_S, T_MAX_S = 0.3, 4.0     # real passes with a flight time outside this are dropped
REACTION_S = 0.7                # players carry on at their velocity this long before reacting
REACH_Q = 0.95
PC_SPEED, PC_SIGMA = 7.0, 0.45  # pitch control: running speed (m/s), logistic scale (s)
PC_RADIUS_M, CELL_M = 35.0, 2.0
RINGS, DIRECTIONS = (1 / 3, 2 / 3, 1.0), 8
CANDIDATES = 1 + len(RINGS) * DIRECTIONS
SWEEPS = 2
TWO_PASS_MAX_M = 30.0           # the current cap, kept as the baseline
STRIDE_HELD_OUT, STRIDE_TRAIN = 2, 10
NEAR_M = 30.0                   # validation: defenders this close to the receiver
MODELS = ["frozen", "velocity", "learned", "pc", "pc_value", "pc_hull"]
REACT_FEATURES = ["defender", "receiver", "passer", "goalkeeper", "in_unit", "x", "y", "vx", "vy",
                  "dx_recv", "dy_recv", "dist_recv", "dx_passer", "dy_passer", "dist_passer",
                  "recv_x", "recv_y", "T"]
_MIRROR = [REACT_FEATURES.index(c) for c in ("y", "vy", "dy_recv", "dy_passer", "recv_y")]
SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"

_OFFSETS = np.array([(0.0, 0.0)] + [(r * math.cos(a), r * math.sin(a)) for r in RINGS
                                    for a in np.linspace(0, 2 * math.pi, DIRECTIONS, endpoint=False)])
_GX, _GY = np.meshgrid(np.arange(-pg.HALF + CELL_M / 2, pg.HALF, CELL_M), np.arange(-34 + CELL_M / 2, 34, CELL_M))
_GRID = np.column_stack([_GX.ravel(), _GY.ravel()])


# --- data -----------------------------------------------------------------------------
def match_meta(match_dir):
    meta = json.loads((match_dir / f"{match_dir.name}_match.json").read_text())
    return ({p["id"]: p["team_id"] for p in meta["players"]},
            {p["id"] for p in meta["players"] if p["player_role"]["acronym"] == "GK"})


def flipped(now, before, s):
    """(pos, vel) of a tracking frame, flipped by s, velocities over pg.VEL_WINDOW_S."""
    pos = {p: (s * x, s * y) for p, (x, y) in now.items()}
    vel = {p: tuple(float(np.clip(s * (a - b) / pg.VEL_WINDOW_S, -pg.MAX_SPEED, pg.MAX_SPEED))
                    for a, b in zip(now[p], before[p])) if p in before else (0.0, 0.0) for p in now}
    return pos, vel


def real_passes(match_dir, pp, team_of, keepers):
    """Completed own-half ground passes against a pressing unit: one scenario per pass
    (state at the snapshot, the passer, the receiver, the flight time T, `after`: everyone
    when he receives it), positions flipped so the team attacks +x."""
    rows = pp.to_dicts()
    cand = []
    for r, n in zip(rows, rows[1:]):
        t0, ta = r["frame_end"] - pg.SNAPSHOT_LAG, n["frame_start"]
        if (r["ground_pass"] and not r["interrupted"] and not r["from_set_piece"] and n["period"] == r["period"]
                and n["team_id"] == r["team_id"] and n["player_id"] != r["player_id"]
                and t0 >= r["frame_start"] and T_MIN_S <= (ta - t0) / pg.FPS <= T_MAX_S):
            cand.append((r, n, t0, ta))
    frames = pg.read_frames(match_dir / f"{match_dir.name}_tracking_extrapolated.jsonl",
                            {f for _, _, t0, ta in cand for f in (t0, t0 - pg.VEL_LAG, ta)})
    out = []
    for r, n, t0, ta in cand:
        now, after = frames.get(t0), frames.get(ta)
        c, j, team = r["player_id"], n["player_id"], r["team_id"]
        if not now or not after or c not in now or j not in now or j not in after:
            continue
        s = -1.0 if r["flip"] else 1.0
        pos, vel = flipped(now, frames.get(t0 - pg.VEL_LAG, {}), s)
        unit = pb.pressing_unit(now, s, team, team_of, keepers)
        if pos[c][0] > 0 or not unit:
            continue
        out.append(dict(match_id=int(match_dir.name), pos=pos, vel=vel, team_of=team_of, keepers=keepers,
                        passer=c, receiver=j, team=team, unit=set(unit), T=(ta - t0) / pg.FPS,
                        after={p: (s * x, s * y) for p, (x, y) in after.items()}))
    return out


def fit_flight(passes):
    """(T(d), a, v): flight time T(d) = a + d / v fitted on real passes (d: passer to
    receiver at the snapshot), clipped to [T_MIN_S, T_MAX_S]."""
    d = np.array([math.dist(sc["pos"][sc["passer"]], sc["pos"][sc["receiver"]]) for sc in passes])
    slope, icpt = np.polyfit(d, np.array([sc["T"] for sc in passes]), 1)
    return (lambda dist: float(np.clip(icpt + slope * dist, T_MIN_S, T_MAX_S))), float(icpt), float(1 / slope)


def label_frames(match_dir, labels, pp, team_of, keepers, stride):
    """The labelled (settled) frames of a match, every `stride`-th: state at t (flipped),
    the carrier, the unit, the label."""
    lab = labels.filter(pl.col("match_id") == int(match_dir.name), pl.col("frame") % stride == 0)
    if SMOKE:
        lab = lab.head(30)
    flip = dict(zip(pp["event_id"], pp["flip"]))
    frames = pg.read_frames(match_dir / f"{match_dir.name}_tracking_extrapolated.jsonl",
                            {f - k for f in lab["frame"] for k in (0, pg.VEL_LAG)})
    out = []
    for r in lab.iter_rows(named=True):
        now = frames.get(r["frame"])
        if not now or r["carrier"] not in now:
            continue
        s = -1.0 if flip[r["event_id"]] else 1.0
        pos, vel = flipped(now, frames.get(r["frame"] - pg.VEL_LAG, {}), s)
        unit = pb.pressing_unit(now, s, r["team_id"], team_of, keepers)
        if unit:
            out.append(dict(match_id=r["match_id"], event_id=r["event_id"], frame=r["frame"], y=r["beat"],
                            pos=pos, vel=vel, team_of=team_of, keepers=keepers, carrier=r["carrier"],
                            team=r["team_id"], unit=set(unit)))
    return out


# --- reaction models ------------------------------------------------------------------
def reaction_features(sc):
    """(ids, X): one row of REACT_FEATURES per player of scenario `sc` (pos, vel,
    team_of, keepers, passer, receiver, team, unit, T)."""
    pos, vel, c, j = sc["pos"], sc["vel"], sc["passer"], sc["receiver"]
    (xc, yc), (xj, yj) = pos[c], pos[j]
    ids = [p for p in pos if p in sc["team_of"]]
    X = [[float(sc["team_of"][p] != sc["team"]), float(p == j), float(p == c), float(p in sc["keepers"]),
          float(p in sc["unit"]), x, y, *vel[p], xj - x, yj - y, math.hypot(xj - x, yj - y),
          xc - x, yc - y, math.hypot(xc - x, yc - y), xj, yj, sc["T"]] for p in ids for x, y in [pos[p]]]
    return ids, np.array(X, np.float64)


def fit_reaction(scenarios):
    """Two gradient-boosting models (dx, dy) on the real passes, mirrored left/right."""
    X, Y = [], []
    for sc in scenarios:
        ids, x = reaction_features(sc)
        keep = [i for i, p in enumerate(ids) if p in sc["after"]]
        X.append(x[keep])
        Y.append(np.array([[sc["after"][p][0] - sc["pos"][p][0], sc["after"][p][1] - sc["pos"][p][1]]
                           for p in np.array(ids, dtype=object)[keep]]))
    X, Y = np.concatenate(X), np.concatenate(Y)
    Xm = X.copy()
    Xm[:, _MIRROR] *= -1
    X, Y = np.concatenate([X, Xm]), np.concatenate([Y, Y * [1, -1]])
    fit = lambda y: HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=0).fit(X, y)
    return fit(Y[:, 0]), fit(Y[:, 1])


def learned_moves(models, scenarios):
    """[{player: (x, y)} after T] for each scenario, from fit_reaction's models."""
    parts = [reaction_features(sc) for sc in scenarios]
    if not parts:
        return []
    X = np.concatenate([x for _, x in parts])
    D = np.column_stack([models[0].predict(X), models[1].predict(X)])
    out, k = [], 0
    for sc, (ids, x) in zip(scenarios, parts):
        moved = dict(sc["pos"])
        for i, p in enumerate(ids):
            moved[p] = _on_pitch(sc["pos"][p][0] + D[k + i, 0], sc["pos"][p][1] + D[k + i, 1])
        out.append(moved)
        k += len(ids)
    return out


def _on_pitch(x, y):
    return float(np.clip(x, -pg.HALF - 2, pg.HALF + 2)), float(np.clip(y, -36, 36))


def velocity_moves(sc):
    return {p: _on_pitch(x + sc["vel"][p][0] * sc["T"], y + sc["vel"][p][1] * sc["T"]) for p, (x, y) in sc["pos"].items()}


def _reach(pts, cells):
    return REACTION_S + np.linalg.norm(pts[:, None, :] - cells[None, :, :], axis=-1) / PC_SPEED


def _control(t_att, t_def):
    """P(team in possession controls the cell), from the two teams' best times."""
    return 1 / (1 + np.exp(-(t_def - t_att) * math.pi / (math.sqrt(3) * PC_SIGMA)))


def focus_cells(center):
    return _GRID[np.hypot(_GRID[:, 0] - center[0], _GRID[:, 1] - center[1]) <= PC_RADIUS_M]


def _value(cells):
    """pc_value's weight of a cell: 0 at the team in possession's goal line, 1 at the
    opponent's."""
    return (cells[:, 0] + pg.HALF) / (2 * pg.HALF)


def control_share(att_xy, def_xy, cells, weight=None):
    """Mean (weighted by `weight`) P(team in possession controls a cell) over `cells`."""
    c = _control(_reach(att_xy, cells).min(0), _reach(def_xy, cells).min(0))
    return float(np.average(c, weights=weight))


def pc_moves(sc, base, reach_speed, valued=False):
    """{player: (x, y)} after T: attackers and the goalkeeper where `base` (the learned
    moves) has them, the outfield defenders minimising the team in possession's pitch
    control (within PC_RADIUS_M of the receiver, or with `valued` over the whole pitch,
    weighted by _value), each within his reach."""
    pos, vel, T = sc["pos"], sc["vel"], sc["T"]
    defs = [p for p in pos if sc["team_of"].get(p) not in (None, sc["team"])]
    movers = [i for i, p in enumerate(defs) if p not in sc["keepers"]]
    cells = _GRID if valued else focus_cells(base[sc["receiver"]])
    weight = _value(cells) if valued else np.ones(len(cells))
    att_xy = np.array([base[p] for p in pos if sc["team_of"].get(p) == sc["team"]])
    t_att = _reach(att_xy, cells).min(0)
    lead = min(T, REACTION_S)
    centre = np.array([[pos[p][0] + vel[p][0] * lead, pos[p][1] + vel[p][1] * lead] if i in movers else base[p]
                       for i, p in enumerate(defs)])
    radius = reach_speed * max(T - REACTION_S, 0.0)
    cur = centre.copy()
    t_def = _reach(cur, cells)
    for _ in range(SWEEPS):
        for i in movers:
            others = np.delete(t_def, i, 0).min(0) if len(defs) > 1 else np.full(len(cells), np.inf)
            cand = centre[i] + radius * _OFFSETS
            cand[:, 0] = np.clip(cand[:, 0], -pg.HALF, pg.HALF)
            cand[:, 1] = np.clip(cand[:, 1], -34, 34)
            tc = _reach(cand, cells)
            k = int(np.argmin(_control(t_att, np.minimum(others, tc)) @ weight))
            cur[i], t_def[i] = cand[k], tc[k]
    return {**base, **{p: (float(cur[i, 0]), float(cur[i, 1])) for i, p in enumerate(defs)}}


def _inside(hull, cells):
    """Mask of `cells` inside a convex hull (pb.convex_hull: counter-clockwise)."""
    a = np.array(hull)
    e = np.roll(a, -1, 0) - a
    cross = e[:, 0, None] * (cells[None, :, 1] - a[:, 1, None]) - e[:, 1, None] * (cells[None, :, 0] - a[:, 0, None])
    return (cross >= 0).all(0)


def hull_control(att_xy, def_xy, outfield_xy):
    """Area (m^2) of the outfield defenders' hull, and how much of it the team in
    possession controls."""
    hull = pb.convex_hull([tuple(p) for p in outfield_xy])
    if hull is None:
        return 0.0, 0.0
    cells = _GRID[_inside(hull, _GRID)]
    if not len(cells):
        return 0.0, 0.0
    c = _control(_reach(att_xy, cells).min(0), _reach(def_xy, cells).min(0))
    return len(cells) * CELL_M ** 2, float(c.sum()) * CELL_M ** 2


def pc_hull_moves(sc, base, reach_speed):
    """{player: (x, y)} after T: attackers and the goalkeeper where `base` (the learned
    moves) has them; the outfield defenders minimise the area of their own convex hull
    (at their new positions, so compressing it counts) that the team in possession
    controls, each within his reach."""
    pos, vel, T = sc["pos"], sc["vel"], sc["T"]
    defs = [p for p in pos if sc["team_of"].get(p) not in (None, sc["team"])]
    out = [i for i, p in enumerate(defs) if p not in sc["keepers"]]
    if len(out) < 3:
        return base
    lead = min(T, REACTION_S)
    centre = np.array([[pos[p][0] + vel[p][0] * lead, pos[p][1] + vel[p][1] * lead] if i in out else base[p]
                       for i, p in enumerate(defs)])
    radius = reach_speed * max(T - REACTION_S, 0.0)
    # only cells that some hull within reach can cover
    lo, hi = centre[out].min(0) - radius, centre[out].max(0) + radius
    cells = _GRID[(_GRID[:, 0] >= lo[0]) & (_GRID[:, 0] <= hi[0]) & (_GRID[:, 1] >= lo[1]) & (_GRID[:, 1] <= hi[1])]
    t_att = _reach(np.array([base[p] for p in pos if sc["team_of"].get(p) == sc["team"]]), cells).min(0)
    cur = centre.copy()
    t_def = _reach(cur, cells)
    for _ in range(SWEEPS):
        for i in out:
            others = np.delete(t_def, i, 0).min(0)
            cand = centre[i] + radius * _OFFSETS
            cand[:, 0] = np.clip(cand[:, 0], -pg.HALF, pg.HALF)
            cand[:, 1] = np.clip(cand[:, 1], -34, 34)
            tc = _reach(cand, cells)
            ctrl = _control(t_att, np.minimum(others, tc))
            # the hull of the others; a candidate inside it leaves it unchanged
            rest = pb.convex_hull([tuple(cur[o]) for o in out if o != i])
            rest_in = _inside(rest, cells) if rest else None
            inside_rest = _inside(rest, cand) if rest else np.zeros(len(cand), bool)
            best, best_k = np.inf, 0
            for k in range(len(cand)):
                if inside_rest[k]:
                    mask = rest_in
                else:
                    hull = pb.convex_hull((rest or [tuple(cur[o]) for o in out if o != i]) + [tuple(cand[k])])
                    mask = _inside(hull, cells) if hull else None
                v = float(ctrl[k][mask].sum()) if mask is not None else 0.0
                if v < best - 1e-9:
                    best, best_k = v, k
            cur[i], t_def[i] = cand[best_k], tc[best_k]
    return {**base, **{defs[i]: (float(cur[i, 0]), float(cur[i, 1])) for i in out}}


def all_moves(scenarios, models, reach_speed, which=None):
    """{model: [{player: (x, y)} after T per scenario]} for `which` (default MODELS)."""
    which = which or MODELS
    learned = learned_moves(models, scenarios)
    make = dict(frozen=lambda: [sc["pos"] for sc in scenarios],
                velocity=lambda: [velocity_moves(sc) for sc in scenarios],
                learned=lambda: learned,
                pc=lambda: [pc_moves(sc, b, reach_speed) for sc, b in zip(scenarios, learned)],
                pc_value=lambda: [pc_moves(sc, b, reach_speed, valued=True) for sc, b in zip(scenarios, learned)],
                pc_hull=lambda: [pc_hull_moves(sc, b, reach_speed) for sc, b in zip(scenarios, learned)])
    return {m: make[m]() for m in which}


# --- P(beat) --------------------------------------------------------------------------
def targets(pos, team_of, team, unit, carrier_x, passer):
    """Teammates (not `passer`) past the unit or in a free pocket no deeper than
    carrier_x, with a way to play on (as in the labels and the notebook's beat_at)."""
    unit_xy = [pos[u] for u in unit if u in pos]
    opp = [pos[p] for p in pos if team_of.get(p) not in (None, team)]
    out = set()
    for p in pos:
        if team_of.get(p) != team or p == passer:
            continue
        how, pocket = pb.classify(pos[p], unit_xy, opp)
        if how or (pocket and pos[p][0] >= carrier_x):
            if pb.onward(pos[p], [pos[m] for m in pos if team_of.get(m) == team and m != p], opp, unit_xy):
                out.add(p)
    return out


def _options(model, graphs):
    return [dict(zip([g["ids"][n] for n in np.flatnonzero(g["opt"])], zip(w, q)))
            for g, (w, q) in zip(graphs, pg.predict(model, graphs))]


def p_beat(frames, gnn, models, reach_speed, flight, which=None):
    """One row per frame: P(beat) under each reaction model, without and with the cap
    (p_{model}_cap30: two-pass routes only up to TWO_PASS_MAX_M of ball travel, the first
    pass at frame t plus the second in that model's state)."""
    first = _options(gnn, [pg.make_graph(f["pos"], f["vel"], f["team_of"], f["keepers"], f["carrier"], f["team"])
                           for f in frames])
    scen, owner = [], []
    for i, (f, opts) in enumerate(zip(frames, first)):
        f["targets"] = targets(f["pos"], f["team_of"], f["team"], f["unit"], f["pos"][f["carrier"]][0], f["carrier"])
        (cx, cy) = f["pos"][f["carrier"]]
        for j in opts:
            if j not in f["targets"]:
                d = math.hypot(f["pos"][j][0] - cx, f["pos"][j][1] - cy)
                scen.append(dict(f, passer=f["carrier"], receiver=j, T=float(flight(d))))
                owner.append((i, j))
    which = which or MODELS
    moves = all_moves(scen, models, reach_speed, which)
    graphs, tg, index = [], [], []
    for m in which:
        for (i, j), sc, moved in zip(owner, scen, moves[m]):
            vel = sc["vel"] if m == "frozen" else {
                p: tuple(float(np.clip((moved[p][k] - sc["pos"][p][k]) / sc["T"], -pg.MAX_SPEED, pg.MAX_SPEED))
                         for k in (0, 1)) for p in moved}
            graphs.append(pg.make_graph(moved, vel, sc["team_of"], sc["keepers"], j, sc["team"]))
            tg.append(frames[i]["targets"] if m == "frozen" else
                      targets(moved, sc["team_of"], sc["team"], sc["unit"], sc["pos"][sc["carrier"]][0], j))
            index.append((m, i, j, moved))
    second = _options(gnn, graphs)
    rows = [dict(match_id=f["match_id"], event_id=f["event_id"], frame=f["frame"], y=f["y"],
                 p_one=sum(w * (1 - q) for j, (w, q) in opts.items() if j in f["targets"]),
                 **{f"p_two_{m}{c}": 0.0 for m in which for c in ("", "_cap30")})
            for f, opts in zip(frames, first)]
    for (m, i, j, moved), opts2, t in zip(index, second, tg):
        f = frames[i]
        w, q = first[i][j]
        first_m = math.dist(f["pos"][f["carrier"]], f["pos"][j])
        for k, (w2, q2) in opts2.items():
            if k in t:
                v = w * (1 - q) * w2 * (1 - q2)
                rows[i][f"p_two_{m}"] += v
                if first_m + math.dist(moved[j], moved[k]) <= TWO_PASS_MAX_M:
                    rows[i][f"p_two_{m}_cap30"] += v
    return pl.DataFrame(rows).with_columns(
        **{f"p_{m}{c}": pl.col("p_one") + pl.col(f"p_two_{m}{c}") for m in which for c in ("", "_cap30")})


# --- validation -----------------------------------------------------------------------
def validate(passes, moves):
    """Per reaction model: position error at the reception (defenders within NEAR_M of
    the receiver, unit players, attackers other than the passer and receiver), and the
    pitch control conceded around the receiver."""
    err = {m: dict(near=[], unit=[], att=[]) for m in MODELS}
    share = {k: ([], [], [], []) for k in ("start", "actual", "learned", "pc", "pc_value", "pc_hull")}
    for k, sc in enumerate(passes):
        jx, jy = sc["pos"][sc["receiver"]]
        for m in MODELS:
            moved = moves[m][k]
            for p, a in sc["after"].items():
                if p not in moved or sc["team_of"].get(p) is None:
                    continue
                e = math.hypot(moved[p][0] - a[0], moved[p][1] - a[1])
                if sc["team_of"][p] == sc["team"]:
                    if p not in (sc["passer"], sc["receiver"]):
                        err[m]["att"].append(e)
                elif p not in sc["keepers"]:
                    if math.hypot(sc["pos"][p][0] - jx, sc["pos"][p][1] - jy) <= NEAR_M:
                        err[m]["near"].append(e)
                    if p in sc["unit"]:
                        err[m]["unit"].append(e)
        base = moves["learned"][k]
        cells = focus_cells(base[sc["receiver"]])
        att = np.array([base[p] for p in sc["pos"] if sc["team_of"].get(p) == sc["team"]])
        defs = [p for p in sc["pos"] if sc["team_of"].get(p) not in (None, sc["team"])]
        lead = min(sc["T"], REACTION_S)
        start = np.array([(sc["pos"][p][0] + sc["vel"][p][0] * lead, sc["pos"][p][1] + sc["vel"][p][1] * lead)
                          for p in defs])
        placed = dict(start=start, actual=np.array([sc["after"].get(p, base[p]) for p in defs]),
                      **{m: np.array([moves[m][k][p] for p in defs]) for m in ("learned", "pc", "pc_value", "pc_hull")})
        outfield = [i for i, p in enumerate(defs) if p not in sc["keepers"]]
        for name, xy in placed.items():
            share[name][0].append(control_share(att, xy, cells))
            share[name][1].append(control_share(att, xy, _GRID, _value(_GRID)))
            area, held = hull_control(att, xy, xy[outfield])
            share[name][2].append(area)
            share[name][3].append(held)
    rows = [dict(model=m, near_mean_m=np.mean(e["near"]), near_median_m=np.median(e["near"]),
                 unit_mean_m=np.mean(e["unit"]), attackers_mean_m=np.mean(e["att"])) for m, e in err.items()]
    rows += [dict(model="actual"), dict(model="start (carried on REACTION_S, then stopped)")]
    key = lambda r: "actual" if r["model"] == "actual" else "start" if r["model"].startswith("start") else r["model"]
    for r in rows:
        local, valued, area, held = share.get(key(r), (None,) * 4)
        r |= dict(control_near_receiver=float(np.mean(local)) if local else None,
                  control_valued=float(np.mean(valued)) if valued else None,
                  hull_m2=float(np.mean(area)) if area else None,
                  hull_held_m2=float(np.mean(held)) if held else None)
    return pl.DataFrame(rows, schema_overrides=dict(near_mean_m=pl.Float64, near_median_m=pl.Float64,
                                                    unit_mean_m=pl.Float64, attackers_mean_m=pl.Float64))


# --- scoring --------------------------------------------------------------------------
def score(df, sample, col):
    y, p = df["y"].to_numpy(), np.clip(df[col].to_numpy(), 1e-4, 1 - 1e-4)
    return dict(sample=sample, model=col, frames=len(y), beat=float(y.mean()), mean_p=float(p.mean()),
                auc=roc_auc_score(y, p) if 0 < y.mean() < 1 else None, log_loss=log_loss(y, p, labels=[0, 1]))


def boot_diff(df, col, base="p_frozen_cap30", reps=1000, seed=0):
    """95% intervals of (AUC, log loss) of `col` minus `base`, resampling possessions."""
    rng = np.random.default_rng(seed)
    key = df.select(pl.struct("match_id", "event_id").rank("dense").alias("k"))["k"].to_numpy() - 1
    groups = [np.flatnonzero(key == g) for g in range(key.max() + 1)]
    y, a, b = df["y"].to_numpy(), np.clip(df[col].to_numpy(), 1e-4, 1 - 1e-4), np.clip(df[base].to_numpy(), 1e-4, 1 - 1e-4)
    d_auc, d_ll = [], []
    for _ in range(reps):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        if y[idx].min() == y[idx].max():
            continue
        d_auc.append(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx]))
        d_ll.append(log_loss(y[idx], a[idx], labels=[0, 1]) - log_loss(y[idx], b[idx], labels=[0, 1]))
    q = lambda v: tuple(np.round(np.percentile(v, [2.5, 97.5]), 4))
    return q(d_auc), q(d_ll)


def load_pass_gnn():
    ck = torch.load(pg.OUT_DIR / "pass_gnn.pt")
    assert ck["option_features"] == pg.OPTION_FEATURES and ck["node_features"] == pg.NODE_FEATURES
    m = pg.PassGNN(np.zeros(len(pg.OPTION_FEATURES)), np.ones(len(pg.OPTION_FEATURES)))
    m.load_state_dict(ck["state"])
    return m.eval()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    t0 = time.time()
    dirs = sorted(d for d in pg.DATA_DIR.iterdir() if d.is_dir())
    if SMOKE:
        dirs = [d for d in dirs if int(d.name) in pg.POSE_MATCHES][:1] + [d for d in dirs if int(d.name) not in pg.POSE_MATCHES][:3]
    labels = pl.read_parquet(pb.OUT_DIR / "press_beat_labels.parquet").filter(pl.col("beat").is_not_null(), pl.col("settled"))
    meta, pps, passes = {}, {}, {}
    for d in dirs:
        meta[d] = match_meta(d)
        pps[d] = pb.load_possessions(d)
        passes[d] = real_passes(d, pps[d], *meta[d])
    allp = [sc for d in dirs for sc in passes[d]]
    print(f"{len(allp)} real passes (completed, ground, own half, against a unit), {time.time() - t0:.0f} s", flush=True)

    flight, icpt, speed = fit_flight(allp)
    print(f"flight time: T = {icpt:.2f} s + d / {speed:.1f} m/s")

    # how far real defenders get from where they would be after carrying on REACTION_S
    ratio = []
    for sc in allp:
        if sc["T"] - REACTION_S < 0.5:
            continue
        lead = REACTION_S
        for p, (x, y) in sc["pos"].items():
            if sc["team_of"].get(p) not in (None, sc["team"]) and p not in sc["keepers"] and p in sc["after"]:
                cx, cy = x + sc["vel"][p][0] * lead, y + sc["vel"][p][1] * lead
                ratio.append(math.hypot(sc["after"][p][0] - cx, sc["after"][p][1] - cy) / (sc["T"] - REACTION_S))
    reach_speed = float(np.quantile(ratio, REACH_Q))
    print(f"reach: {REACH_Q:.0%} of defenders get within {reach_speed:.1f} m/s x (T - {REACTION_S} s) "
          f"(median {np.median(ratio):.1f} m/s)")

    # learned reaction, cross-fitted over folds of whole matches
    matches = [int(d.name) for d in dirs]
    fold_of = {m: k % N_FOLDS for k, m in enumerate(matches)}
    models = {}
    for k in sorted(set(fold_of.values())):
        models[k] = fit_reaction([sc for sc in allp if fold_of[sc["match_id"]] != k])
    print(f"learned reaction: {len(models)} fold models, {time.time() - t0:.0f} s", flush=True)

    # 1. validation on the real passes
    moves = {m: [] for m in MODELS}
    for d in dirs:
        mv = all_moves(passes[d], models[fold_of[int(d.name)]], reach_speed)
        for m in MODELS:
            moves[m] += mv[m]
    val = validate(allp, moves)
    pl.Config.set_tbl_width_chars(200)
    pl.Config.set_tbl_rows(40)
    print("\nvalidation on real passes: position error at the reception (m), and the team in possession's "
          "pitch control within 35 m of the receiver:")
    print(val)
    val.write_csv(OUT_DIR / "press_reaction_validation.csv")
    print(f"{time.time() - t0:.0f} s", flush=True)

    # 2. P(beat) under each model
    gnn = load_pass_gnn()
    preds = []
    for d in dirs:
        m = int(d.name)
        fr = label_frames(d, labels, pps[d], *meta[d], STRIDE_HELD_OUT if m in pg.POSE_MATCHES else STRIDE_TRAIN)
        preds.append(p_beat(fr, gnn, models[fold_of[m]], reach_speed, flight))
        print(f"{m}: {len(fr)} frames, {time.time() - t0:.0f} s", flush=True)
    preds = pl.concat(preds)
    preds.write_parquet(OUT_DIR / "press_reaction_preds.parquet")
    cols = ["p_one"] + [f"p_{m}{c}" for m in MODELS for c in ("_cap30", "")]
    pose = preds.filter(pl.col("match_id").is_in(list(pg.POSE_MATCHES)))
    train = preds.filter(~pl.col("match_id").is_in(list(pg.POSE_MATCHES)))
    scores = pl.DataFrame([score(pose, "pose matches (pass GNN held out)", c) for c in cols]
                          + [score(train, "18 other matches", c) for c in cols])
    print("\nP(beat) against the labels:")
    print(scores)
    scores.write_csv(OUT_DIR / "press_reaction_scores.csv")
    for name, df in [("pose matches", pose), ("18 other matches", train)]:
        if SMOKE:
            break
        for c in [f"p_{m}" for m in MODELS]:
            auc, ll = boot_diff(df, c)
            print(f"  {name}: {c} - p_frozen_cap30: AUC {auc}, log loss {ll}")
    print(f"done, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
