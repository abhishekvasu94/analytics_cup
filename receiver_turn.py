"""DRAFT: which passes can a player play straight after receiving, given the way he is
facing? Body pose (SkillCorner, the two pose matches) for the two-pass part of P(beat):
the plan is to give w_k|j (where j passes next) only to the options accessible from the
way j faces when the ball reaches him, renormalised.

Receptions: an open-play ground pass from a teammate (SkillCorner player_possession
events: the previous possession is the same team's, ends in a ground pass, and is not
interrupted), received in the own half, and the receiver's own possession ends in a pass
(ground or high). Positions flipped so the team attacks +x.
  facing      the receiver's body orientation from the pose joints: the left-minus-right
              shoulder and hip lines (pitch plane) turned 90 degrees clockwise, averaged
              (unit vectors), over the pose frames within FACING_WINDOW_S of the moment;
              joints with p90 error above MAX_ERR_CM are not used
  at          the reception (his possession's first frame), REACT_S before it, and at the
              passer's snapshot (pass_gnn.SNAPSHOT_LAG frames before the passer's possession
              ends: the moment P(beat) is computed on, a flight time before the reception)
  incoming    direction from the receiver to where the pass came from (the passer at the
              end of his possession)
  outgoing    direction of his next pass: to the next receiver at the start of his
              possession if a teammate got it, else to the intended receiver at release
  angles      (degrees, 0-180) out_vs_facing: outgoing against facing at the reception;
              in_vs_facing: incoming (towards the passer) against facing; out_vs_in: outgoing
              against incoming (0 = straight back to the passer, 180 = on in the pass's
              direction), which needs no pose; facing_vs_goal: facing against +x
  time_s      his time on the ball (possession frames / 10)
Summaries: where quick passes (time_s <= QUICK_S) go relative to the facing, time on
the ball against the angle, whether the facing at the reception can be told from the
incoming direction or the facing just before, and the pass outcome against the angle.

Output: outputs/receiver_turn/receptions.parquet.

    python receiver_turn.py
"""
import json
import math
import time
import zipfile
from pathlib import Path

import numpy as np
import polars as pl

import pass_gnn as pg

OUT_DIR = Path(__file__).resolve().parent / "outputs" / "receiver_turn"
POSE_ZIP = Path.home() / (".cache/huggingface/hub/datasets--SkillCorner--opendata-bodypose/snapshots/"
                          "a62e1ec1e3b82952042a7f7fa9dafd77c0e0822a/raw/{}.jsonl.zip")
POSE_FPS = 25
FACING_WINDOW_S = 0.12      # pose frames within this of the moment are averaged (about 7 frames)
REACT_S = 0.5               # the facing "just before" the reception
MAX_ERR_CM = 30.0
QUICK_S = 1.0
ACCESS_DEG = 100.0         # accessible straight after receiving: within this of the facing (about 90% of quick passes)
ANGLE_BINS = list(range(0, 181, 30))


# --- events ---------------------------------------------------------------------------
def receptions(match_dir):
    """One row per reception (see the docstring), from the dynamic events."""
    match_id = int(match_dir.name)
    ev = pl.read_csv(match_dir / f"{match_id}_dynamic_events.csv", infer_schema_length=100_000)
    pp = ev.filter(pl.col("event_type") == "player_possession").sort("frame_start")
    high = pl.col("high_pass").fill_null(pl.col("pass_range") == "long").fill_null(True)
    pp = pp.with_columns(ground_pass=(pl.col("end_type") == "pass") & ~high,
                         interrupted=pl.col("game_interruption_after").is_not_null(),
                         restart=pl.col("game_interruption_before").is_not_null())
    rows = pp.to_dicts()
    out = []
    for prev, r, nxt in zip(rows, rows[1:], rows[2:] + [None]):
        if (prev["period"] != r["period"] or prev["team_id"] != r["team_id"] or not prev["ground_pass"]
                or prev["interrupted"] or r["restart"] or r["end_type"] != "pass" or r["player_id"] == prev["player_id"]):
            continue
        to_mate = nxt is not None and nxt["period"] == r["period"] and nxt["team_id"] == r["team_id"]
        out.append(dict(match_id=match_id, period=r["period"], receiver=r["player_id"], passer=prev["player_id"],
                        pass_from=prev["frame_end"], start=r["frame_start"], end=r["frame_end"],
                        next_receiver=nxt["player_id"] if to_mate else r["player_targeted_id"],
                        next_at=nxt["frame_start"] if to_mate else r["frame_end"],
                        next_failed=not to_mate or (r["pass_outcome"] != "successful"),
                        next_ground=bool(r["ground_pass"]), flip=r["attacking_side"] == "right_to_left"))
    return [o for o in out if o["next_receiver"] is not None and not (isinstance(o["next_receiver"], float) and math.isnan(o["next_receiver"]))]


# --- pose -----------------------------------------------------------------------------
def _facing(joints):
    """Unit facing vector (pitch plane) from the shoulder and hip lines, or None."""
    vs = []
    for l, r in (("lShoulder", "rShoulder"), ("lHip", "rHip")):
        a, b = joints.get(l), joints.get(r)
        if not a or not b or a["p90_mae_cm"] > MAX_ERR_CM or b["p90_mae_cm"] > MAX_ERR_CM:
            continue
        sx, sy = a["xyz"][0] - b["xyz"][0], a["xyz"][1] - b["xyz"][1]
        n = math.hypot(sx, sy)
        if n > 0.05:
            vs.append((sy / n, -sx / n))            # left-minus-right turned 90 degrees clockwise
    if not vs:
        return None
    x, y = np.mean(vs, axis=0)
    n = math.hypot(x, y)
    return (x / n, y / n) if n > 0.3 else None      # shoulders and hips roughly agree


def read_facings(match_id, wanted):
    """{(pose_frame, player): facing} for the wanted pose frames ({pose_frame: {players}}),
    streaming the match's pose archive."""
    out = {}
    with zipfile.ZipFile(str(POSE_ZIP).format(match_id)) as z, z.open(f"{match_id}.jsonl") as fh:
        for line in fh:
            k = line.index(b",")
            frame = int(line[line.index(b":") + 1:k])
            if frame not in wanted:
                continue
            for p in json.loads(line)["player_data"]:
                if p["player_id"] in wanted[frame] and p.get("joints"):
                    f = _facing(p["joints"])
                    if f:
                        out[(frame, p["player_id"])] = f
    return out


def _pose_frames(t):
    """Pose frames within FACING_WINDOW_S of tracking frame t."""
    c = t * POSE_FPS / pg.FPS
    w = FACING_WINDOW_S * POSE_FPS
    return range(math.ceil(c - w), math.floor(c + w) + 1)


def facing_at(facings, t, player):
    vs = [facings[(f, player)] for f in _pose_frames(t) if (f, player) in facings]
    if not vs:
        return None
    x, y = np.mean(vs, axis=0)
    n = math.hypot(x, y)
    return (x / n, y / n) if n > 0.3 else None


def angle(u, v):
    """Angle (degrees, 0-180) between two vectors."""
    nu, nv = math.hypot(*u), math.hypot(*v)
    if nu == 0 or nv == 0:
        return None
    c = (u[0] * v[0] + u[1] * v[1]) / (nu * nv)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def signed(u, v):
    """Signed angle (degrees, -180..180) from u to v (counter-clockwise positive)."""
    return math.degrees(math.atan2(u[0] * v[1] - u[1] * v[0], u[0] * v[0] + u[1] * v[1]))


# --- main -----------------------------------------------------------------------------
def build(match_id):
    match_dir = pg.DATA_DIR / str(match_id)
    recs = receptions(match_dir)
    react = round(REACT_S * pg.FPS)
    frames = pg.read_frames(match_dir / f"{match_id}_tracking_extrapolated.jsonl",
                            {f for r in recs for f in (r["pass_from"], r["start"], r["end"], r["next_at"],
                                                       r["start"] - react, r["start"] - react - pg.VEL_LAG)})
    wanted = {}
    for r in recs:
        for t in (r["start"], r["start"] - react, r["pass_from"] - pg.SNAPSHOT_LAG):
            for f in _pose_frames(t):
                wanted.setdefault(f, set()).add(r["receiver"])
    t0 = time.time()
    facings = read_facings(match_id, wanted)
    print(f"{match_id}: {len(recs)} receptions, pose read in {time.time() - t0:.0f} s", flush=True)
    rows = []
    for r in recs:
        s = -1.0 if r["flip"] else 1.0
        P = lambda t, p: (s * frames[t][p][0], s * frames[t][p][1]) if t in frames and p in frames[t] else None
        rx, past, pas, out_from, out_to = (P(r["start"], r["receiver"]), P(r["start"] - react, r["receiver"]),
                                          P(r["pass_from"], r["passer"]), P(r["end"], r["receiver"]),
                                          P(r["next_at"], r["next_receiver"]))
        if None in (rx, pas, out_from, out_to) or rx[0] > 0:            # own half only
            continue
        fs = facing_at(facings, r["start"], r["receiver"])
        fb = facing_at(facings, r["start"] - react, r["receiver"])
        fsnap = facing_at(facings, r["pass_from"] - pg.SNAPSHOT_LAG, r["receiver"])
        flip = lambda v: None if v is None else (s * v[0], s * v[1])
        fs, fb, fsnap = flip(fs), flip(fb), flip(fsnap)
        inc = (pas[0] - rx[0], pas[1] - rx[1])
        out = (out_to[0] - out_from[0], out_to[1] - out_from[1])
        before = P(r["start"] - react - pg.VEL_LAG, r["receiver"])
        move = (past[0] - before[0], past[1] - before[1]) if past and before else None
        rows.append(dict(match_id=r["match_id"], start=r["start"], receiver=r["receiver"], x=rx[0], y=rx[1],
                         time_s=(r["end"] - r["start"]) / pg.FPS, next_failed=r["next_failed"], next_ground=r["next_ground"],
                         pass_m=math.hypot(*out), out_forward_m=out[0], has_pose=fs is not None,
                         out_vs_facing=angle(fs, out) if fs else None,
                         out_vs_facing_signed=signed(fs, out) if fs else None,
                         in_vs_facing=angle(fs, inc) if fs else None,
                         facing_vs_goal=angle(fs, (1.0, 0.0)) if fs else None,
                         before_vs_facing=angle(fb, fs) if fs and fb else None,
                         in_vs_before=angle(fb, inc) if fb else None,
                         move_vs_facing=angle(move, fs) if fs and move and math.hypot(*move) > 0.4 else None,
                         snap_s=(r["start"] - r["pass_from"] + pg.SNAPSHOT_LAG) / pg.FPS,
                         snap_vs_facing=angle(fsnap, fs) if fs and fsnap else None,
                         out_vs_snap=angle(fsnap, out) if fsnap else None,
                         out_vs_in=angle(inc, out),
                         fx=fs[0] if fs else None, fy=fs[1] if fs else None,
                         snap_fx=fsnap[0] if fsnap else None, snap_fy=fsnap[1] if fsnap else None,
                         in_x=inc[0], in_y=inc[1], out_x=out[0], out_y=out[1]))
    return pl.DataFrame(rows)


def summarise(df):
    pl.Config.set_tbl_rows(30)
    pl.Config.set_tbl_width_chars(200)
    pose = df.filter(pl.col("has_pose"))
    print(f"\n{df.height} own-half receptions followed by a pass; {pose.height} with the receiver's pose at the reception "
          f"({pose.height / df.height:.0%})")
    binned = lambda c: (pl.col(c) // 30 * 30).clip(0, 150).cast(pl.Int32).alias(f"{c}_bin")

    print(f"\n1. where the next pass goes relative to his facing at the reception (0 = straight ahead of him); "
          f"quick = on the ball <= {QUICK_S} s:")
    print(pose.with_columns(quick=pl.col("time_s") <= QUICK_S).group_by(binned("out_vs_facing"))
          .agg(n=pl.len(), quick=pl.col("quick").sum(), slow=(~pl.col("quick")).sum()).sort("out_vs_facing_bin")
          .with_columns(share_of_quick=pl.col("quick") / pl.col("quick").sum(),
                        share_of_slow=pl.col("slow") / pl.col("slow").sum()))
    q = pose.filter(pl.col("time_s") <= QUICK_S)["out_vs_facing"]
    print(f"   quick passes: median {q.median():.0f} deg, 75% within {q.quantile(0.75):.0f}, "
          f"90% within {q.quantile(0.9):.0f}, 95% within {q.quantile(0.95):.0f}")

    print("\n2. time on the ball against that angle:")
    print(pose.group_by(binned("out_vs_facing")).agg(
        n=pl.len(), median_s=pl.col("time_s").median(), mean_s=pl.col("time_s").mean(),
        quick=(pl.col("time_s") <= QUICK_S).mean(), failed=pl.col("next_failed").mean()).sort("out_vs_facing_bin"))

    print("\n3. can the facing at the reception be told without it? (angles in degrees)")
    for c, what in [("in_vs_facing", "towards the passer vs facing at the reception"),
                    ("before_vs_facing", f"facing {REACT_S} s before vs at the reception"),
                    ("move_vs_facing", "movement direction just before vs facing"),
                    ("in_vs_before", f"towards the passer vs facing {REACT_S} s before")]:
        v = pose[c].drop_nulls()
        print(f"   {what}: n {len(v)}, median {v.median():.0f}, 75% within {v.quantile(0.75):.0f}, "
              f"90% within {v.quantile(0.9):.0f}")

    sn = pose.filter(pl.col("snap_vs_facing").is_not_null())
    v = sn["snap_vs_facing"]
    print(f"   facing at the passer's snapshot ({sn['snap_s'].median():.1f} s before, median) vs at the reception: "
          f"n {len(v)}, median {v.median():.0f}, 75% within {v.quantile(0.75):.0f}, 90% within {v.quantile(0.9):.0f}")
    print(sn.group_by(gap=(pl.col("snap_s") // 0.5 * 0.5).clip(0.5, 3.0)).agg(
        n=pl.len(), median_deg=pl.col("snap_vs_facing").median(),
        p75_deg=pl.col("snap_vs_facing").quantile(0.75)).sort("gap"))
    quick = sn.filter(pl.col("time_s") <= QUICK_S)
    print(f"   quick passes within {ACCESS_DEG:.0f} deg of the facing: at the reception "
          f"{(quick['out_vs_facing'] <= ACCESS_DEG).mean():.0%}, at the snapshot {(quick['out_vs_snap'] <= ACCESS_DEG).mean():.0%}; "
          f"slower passes: {(sn.filter(pl.col('time_s') > QUICK_S)['out_vs_facing'] <= ACCESS_DEG).mean():.0%} and "
          f"{(sn.filter(pl.col('time_s') > QUICK_S)['out_vs_snap'] <= ACCESS_DEG).mean():.0%}")

    print("\n4. the same question without pose: next pass against the incoming direction "
          "(0 = back to the passer, 180 = on in the pass's direction), all receptions:")
    print(df.with_columns(quick=pl.col("time_s") <= QUICK_S).group_by(binned("out_vs_in")).agg(
        n=pl.len(), median_s=pl.col("time_s").median(), quick=pl.col("quick").mean(),
        failed=pl.col("next_failed").mean()).sort("out_vs_in_bin"))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pl.concat([build(m) for m in sorted(pg.POSE_MATCHES)])
    df.write_parquet(OUT_DIR / "receptions.parquet")
    summarise(df)


if __name__ == "__main__":
    main()
