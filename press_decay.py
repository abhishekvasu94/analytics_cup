"""P(beat) with the two-pass routes discounted by how long they take, in place of the 30 m cap.

    P(beat) = sum_j w_j (1 - q_j) 1(j target)
            + sum_(j,k) w_j (1 - q_j) w_k|j (1 - q_k|j) 1(k target) exp(-T_jk / tau)

T_jk = T(d_cj) + T(d_jk): the ball time of the route, from the flight-time fit of
press_reaction (T(d) = a + d / v, on real own-half passes against a pressing unit). A
constant hazard: in each second the route takes, the press recovers (or the move breaks
down) with the same chance. Everyone frozen at frame t, as in the notebook's beat_at
(press_reaction showed the learned reaction changes P(beat) by under a point).

tau is fitted by log loss on the press_beat labels (settled frames), cross-fitted over
press_reaction's N_FOLDS folds of whole matches. Compared, against the same labels:
  p_one        one pass only
  p_cap30      the current hard cap: d_cj + d_jk <= 30 m
  p_uncapped   every route counts in full
  p_cap_fit    a hard cap on d_cj + d_jk, its distance fitted the same way as tau
  p_decay      the exponential discount above
  p_const      every two-pass route weighted by one constant lambda, fitted the same way
               (the decay's T_jk is 2.4-8 s for every route, so it is close to a constant;
               this checks whether the dependence on the route's time adds anything)
on the two pose matches (the pass GNN held out) and the 18 others, with possession-
bootstrapped intervals for each minus p_cap30.

Two stages: the routes (pass GNN on every frame and route; slow) are cached, the fit
is not.
Outputs (outputs/press_decay/): routes.parquet (one row per route: its value
w (1-q) w2 (1-q2), distance and time), frames.parquet (one row per frame: label, p_one),
preds.parquet, scores.csv, tau.csv (tau, the fitted cap and lambda per fold and on all).

    python press_decay.py          (routes if not cached, then the fit)
    python press_decay.py routes   (recompute the routes)
    python press_decay.py smoke    (4 matches, few frames, nothing cached)
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from sklearn.metrics import log_loss

import gnn_common as common
import press_beat as pb
import press_reaction as pr

OUT_DIR = Path(__file__).resolve().parent / "outputs" / "press_decay"
TAU_GRID = np.exp(np.linspace(np.log(0.2), np.log(60.0), 400))   # s
CAP_GRID = np.arange(10.0, 90.5, 0.5)                             # m
LAM_GRID = np.linspace(0.0, 1.0, 201)
SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"
pr.SMOKE = SMOKE


# --- stage 1: the routes ----------------------------------------------------------------
def frame_routes(frames, gnn, flight):
    """(frames table, routes table) for the labelled frames of one match, everyone frozen."""
    first = pr._options(gnn, [common.make_graph(f["pos"], f["vel"], f["team_of"], f["keepers"], f["carrier"], f["team"])
                              for f in frames])
    graphs, owner = [], []
    for i, (f, opts) in enumerate(zip(frames, first)):
        f["targets"] = pr.targets(f["pos"], f["team_of"], f["team"], f["unit"], f["pos"][f["carrier"]][0], f["carrier"])
        for j in opts:
            if j not in f["targets"]:
                graphs.append(common.make_graph(f["pos"], f["vel"], f["team_of"], f["keepers"], j, f["team"]))
                owner.append((i, j))
    second = pr._options(gnn, graphs)
    fr = [dict(match_id=f["match_id"], event_id=f["event_id"], frame=f["frame"], y=f["y"],
               p_one=sum(w * (1 - q) for j, (w, q) in opts.items() if j in f["targets"]))
          for f, opts in zip(frames, first)]
    routes = []
    for (i, j), opts2 in zip(owner, second):
        f = frames[i]
        w, q = first[i][j]
        d1 = math.dist(f["pos"][f["carrier"]], f["pos"][j])
        for k, (w2, q2) in opts2.items():
            if k in f["targets"]:
                d2 = math.dist(f["pos"][j], f["pos"][k])
                routes.append(dict(match_id=f["match_id"], frame=f["frame"], value=w * (1 - q) * w2 * (1 - q2),
                                   dist_m=d1 + d2, time_s=flight(d1) + flight(d2)))
    schema = dict(match_id=pl.Int64, frame=pl.Int64, value=pl.Float64, dist_m=pl.Float64, time_s=pl.Float64)
    return pl.DataFrame(fr), pl.DataFrame(routes, schema=schema)


def build_routes():
    t0 = time.time()
    dirs = sorted(d for d in common.DATA_DIR.iterdir() if d.is_dir())
    if SMOKE:
        dirs = [d for d in dirs if int(d.name) in common.POSE_MATCHES][:1] + [d for d in dirs if int(d.name) not in common.POSE_MATCHES][:3]
    labels = pl.read_parquet(pb.OUT_DIR / "press_beat_labels.parquet").filter(pl.col("beat").is_not_null(), pl.col("settled"))
    meta = {d: pr.match_meta(d) for d in dirs}
    pps = {d: pb.load_possessions(d) for d in dirs}
    flight, icpt, speed = pr.fit_flight([sc for d in dirs for sc in pr.real_passes(d, pps[d], *meta[d])])
    print(f"flight time: T = {icpt:.2f} s + d / {speed:.1f} m/s, {time.time() - t0:.0f} s", flush=True)
    gnn = pr.load_pass_gnn()
    frames, routes = [], []
    for d in dirs:
        m = int(d.name)
        fr = pr.label_frames(d, labels, pps[d], *meta[d], pr.STRIDE_HELD_OUT if m in common.POSE_MATCHES else pr.STRIDE_TRAIN)
        a, b = frame_routes(fr, gnn, flight)
        frames.append(a)
        routes.append(b)
        print(f"{m}: {a.height} frames, {b.height} routes, {time.time() - t0:.0f} s", flush=True)
    return pl.concat(frames), pl.concat(routes)


# --- stage 2: the fit -------------------------------------------------------------------
class Routes:
    """The routes of a frames table, for fast P(beat) under any weighting."""

    def __init__(self, frames, routes):
        idx = frames.select("match_id", "frame").with_row_index("i")
        r = routes.join(idx, on=["match_id", "frame"])
        self.n, self.i = frames.height, r["i"].to_numpy()
        self.value, self.dist, self.time = r["value"].to_numpy(), r["dist_m"].to_numpy(), r["time_s"].to_numpy()
        self.one, self.y = frames["p_one"].to_numpy(), frames["y"].to_numpy()

    def p(self, weight):
        return self.one + np.bincount(self.i, self.value * weight, minlength=self.n)

    def decay(self, tau):
        return self.p(np.exp(-self.time / tau))

    def cap(self, metres):
        return self.p((self.dist <= metres).astype(float))

    def loss(self, p):
        return log_loss(self.y, np.clip(p, 1e-4, 1 - 1e-4), labels=[0, 1])


def fit(r):
    """(tau, cap, lambda): the log-loss-best of each over its grid."""
    tau = TAU_GRID[int(np.argmin([r.loss(r.decay(t)) for t in TAU_GRID]))]
    cap = CAP_GRID[int(np.argmin([r.loss(r.cap(c)) for c in CAP_GRID]))]
    lam = LAM_GRID[int(np.argmin([r.loss(r.p(np.full(len(r.value), g))) for g in LAM_GRID]))]
    return float(tau), float(cap), float(lam)


def predictions(frames, routes):
    """frames with p_one, p_cap30, p_uncapped and the cross-fitted p_cap_fit, p_decay, p_const."""
    matches = sorted(frames["match_id"].unique().to_list())
    fold_of = {m: k % pr.N_FOLDS for k, m in enumerate(matches)}
    frames = frames.with_columns(fold=pl.col("match_id").replace_strict(fold_of))
    out, taus = [], []
    for k in sorted(set(fold_of.values())):
        test, train = frames.filter(pl.col("fold") == k), frames.filter(pl.col("fold") != k)
        tau, cap, lam = fit(Routes(train, routes))
        taus.append(dict(fold=k, matches=", ".join(str(m) for m in matches if fold_of[m] == k), tau_s=tau, cap_m=cap,
                         lam=lam))
        r = Routes(test, routes)
        out.append(test.with_columns(p_cap30=r.cap(pr.TWO_PASS_MAX_M), p_uncapped=r.p(np.ones(len(r.value))),
                                     p_cap_fit=r.cap(cap), p_decay=r.decay(tau), p_const=r.p(np.full(len(r.value), lam))))
    tau, cap, lam = fit(Routes(frames, routes))
    taus.append(dict(fold=None, matches="all", tau_s=tau, cap_m=cap, lam=lam))
    return pl.concat(out), pl.DataFrame(taus)


def main():
    out_dir = OUT_DIR / "smoke" if SMOKE else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    if SMOKE or "routes" in sys.argv[1:] or not (out_dir / "routes.parquet").exists():
        frames, routes = build_routes()
        frames.write_parquet(out_dir / "frames.parquet")
        routes.write_parquet(out_dir / "routes.parquet")
    frames, routes = pl.read_parquet(out_dir / "frames.parquet"), pl.read_parquet(out_dir / "routes.parquet")
    print(f"{frames.height} frames ({frames['y'].mean():.1%} beaten), {routes.height} two-pass routes")

    preds, taus = predictions(frames, routes)
    preds.write_parquet(out_dir / "preds.parquet")
    taus.write_csv(out_dir / "tau.csv")
    pl.Config.set_tbl_width_chars(200)
    pl.Config.set_tbl_rows(40)
    all_tau = taus.filter(pl.col("matches") == "all")
    print("\nfitted per fold (on the other folds), and on all frames:")
    print(taus)
    t = all_tau["tau_s"][0]
    print(f"tau {t:.2f} s: a route's weight halves every {t * math.log(2):.2f} s of ball time; "
          f"a 3 s route (two ~10 m passes) keeps {math.exp(-3 / t):.0%}, a 5 s one (two ~30 m) {math.exp(-5 / t):.0%}")

    cols = ["p_one", "p_cap30", "p_uncapped", "p_cap_fit", "p_decay", "p_const"]
    pose = preds.filter(pl.col("match_id").is_in(list(common.POSE_MATCHES)))
    rest = preds.filter(~pl.col("match_id").is_in(list(common.POSE_MATCHES)))
    samples = [("pose matches (pass GNN held out)", pose), ("18 other matches", rest)]
    scores = pl.DataFrame([pr.score(df, name, c) for name, df in samples if df.height for c in cols])
    print("\nP(beat) against the labels (tau and the fitted cap cross-fitted by match):")
    print(scores)
    scores.write_csv(out_dir / "scores.csv")
    if not SMOKE:
        for name, df in samples:
            for c, base in [("p_one", "p_cap30"), ("p_uncapped", "p_cap30"), ("p_cap_fit", "p_cap30"),
                            ("p_decay", "p_cap30"), ("p_const", "p_cap30"), ("p_decay", "p_const")]:
                auc, ll = pr.boot_diff(df, c, base=base)
                print(f"  {name}: {c} - {base}: AUC {auc}, log loss {ll}")


if __name__ == "__main__":
    main()
