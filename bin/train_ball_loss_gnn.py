#!/usr/bin/env python3
"""Train the ball-loss GNN (tracking_gnn.ball_loss_gnn): grouped cross-validation over
N_FOLDS folds of whole matches, scored on the held-out windows (on_ball on the keep
windows) with the smoothness check, then the final model on all 18 matches.

Outputs (outputs/ball_loss_gnn/): ball_loss_gnn_cv_scores.csv,
ball_loss_gnn_smoothness.csv, ball_loss_gnn.pt.

    bin/train_ball_loss_gnn.py
"""
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from tracking_gnn import ball_loss_gnn as lg
from tracking_gnn import gnn_common as common

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "ball_loss_gnn"
SEED = 0
N_FOLDS = 6

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    df, graphs = lg.build()
    print(f"{len(graphs)} windows with the carrier tracked ({df.select('match_id', 'event_id').n_unique()} possessions, "
          f"{df['match_id'].n_unique()} matches); released {df['release'].mean():.1%} of windows, dispossessed "
          f"{df['on_ball'].mean():.1%} ({df.filter(pl.col('release') == 0)['on_ball'].mean():.1%} of keep windows); "
          f"{time.time() - t0:.0f} s", flush=True)
    matches = df["match_id"].to_numpy()
    keep = df["release"].to_numpy() == 0
    scored = {t: keep if t == "on_ball" else np.ones(len(df), bool) for t in lg.TARGETS}   # on_ball is P(. | keep)
    order = sorted(set(matches))
    oof = {t: {"GNN": np.zeros(len(df)), "base rate": np.zeros(len(df))} for t in lg.TARGETS}
    smooth = []
    for k in range(N_FOLDS):
        test_m = set(order[k::N_FOLDS])
        train_m = [m for m in order if m not in test_m]
        val_m = set(train_m[:common.N_VAL_MATCHES])
        te_ = np.isin(matches, list(test_m))
        tr = [i for i in range(len(df)) if matches[i] not in test_m | val_m]
        va = [i for i in range(len(df)) if matches[i] in val_m]
        t1 = time.time()
        model, epochs = lg.train(graphs, tr, va, SEED)
        test_idx = np.flatnonzero(te_)
        p = lg.predict(model, [graphs[i] for i in test_idx])
        for j, t in enumerate(lg.TARGETS):
            y = df[t].to_numpy()
            oof[t]["GNN"][te_] = p[:, j]
            oof[t]["base rate"][te_] = y[~te_ & scored[t]].mean()
        pick = rng.choice(test_idx, min(lg.SMOOTH_WINDOWS // N_FOLDS, len(test_idx)), replace=False)
        smooth.append(lg.smoothness(model, [graphs[i] for i in pick], rng))
        print(f"fold {k + 1}/{N_FOLDS}: {len(tr)} training, {te_.sum()} test, {epochs} epochs, "
              f"{time.time() - t1:.0f} s", flush=True)

    out = []
    pl.Config.set_tbl_width_chars(160)
    for t in lg.TARGETS:
        s = scored[t]
        rows = lg.scores(df[t].to_numpy()[s], {m: v[s] for m, v in oof[t].items()})
        out += [r | dict(target=t) for r in rows]
        print(f"\ntarget {t} (rate {df[t].to_numpy()[s].mean():.1%} of the {s.sum()} windows it is scored on), "
              f"grouped CV, {N_FOLDS} folds of whole matches:")
        print(pl.DataFrame(rows))
    smooth = pl.concat(smooth)
    print("\nchange in P(on the ball) when one opponent within 30 m moves 1 m:")
    print(smooth.select(pl.len().alias("moves"), *[pl.col("gnn").quantile(q).alias(f"gnn_p{int(100 * q)}")
                                                    for q in (0.5, 0.95, 0.99)]))

    val_m = set(order[:common.N_VAL_MATCHES])
    model, epochs = lg.train(graphs, [i for i in range(len(df)) if matches[i] not in val_m],
                             [i for i in range(len(df)) if matches[i] in val_m], SEED)
    torch.save(dict(state=model.state_dict(), targets=lg.TARGETS, node_features=common.NODE_FEATURES),
               OUT_DIR / "ball_loss_gnn.pt")
    print(f"final model: {epochs} epochs; wrote to {OUT_DIR}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
