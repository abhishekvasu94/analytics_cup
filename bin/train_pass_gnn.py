#!/usr/bin/env python3
"""Train the pass GNN (tracking_gnn.pass_gnn): grouped cross-validation over
N_FOLDS folds of whole matches, scored on the held-out own-half passes with the
smoothness check (pg.cross_validate), then the final model on every match.

Outputs (outputs/pass_gnn/): pass_gnn_cv_scores_22.csv, pass_gnn_smoothness_22.csv and
pass_gnn_22.pt.

    bin/train_pass_gnn.py
"""
import time
from pathlib import Path

import polars as pl
import torch

from tracking_gnn import gnn_common as common
from tracking_gnn import pass_gnn as pg

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "pass_gnn"
SEED = 0
N_FOLDS = 6


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    t0 = time.time()
    samples = pg.build()
    own = sum(g["own_half"] for g in samples)
    print(f"{len(samples)} open-play passes ({own} in the own half), "
          f"{len({g['match_id'] for g in samples})} matches, {time.time() - t0:.0f} s")
    scores, smooth = pg.cross_validate(samples, N_FOLDS, SEED)
    print(f"grouped CV ({N_FOLDS} folds of whole matches), scored on own-half passes:")
    print(scores)
    print("change in onward risk sum(w q) when one opponent moves 1 m:")
    print(smooth.select(pl.len().alias("moves"), *[pl.col("gnn").quantile(q).alias(f"p{int(100 * q)}")
                                                    for q in (0.5, 0.95, 0.99)]))

    matches = sorted({g["match_id"] for g in samples})
    val_m = set(matches[:common.N_VAL_MATCHES])
    model, epochs = pg.train(samples, [i for i, g in enumerate(samples) if g["match_id"] not in val_m],
                             [i for i, g in enumerate(samples) if g["match_id"] in val_m], SEED)
    torch.save(dict(state=model.state_dict(), node_features=common.NODE_FEATURES), OUT_DIR / "pass_gnn_22.pt")
    print(f"final model: {epochs} epochs; wrote pass_gnn_cv_scores_22.csv pass_gnn_smoothness_22.csv pass_gnn_22.pt to",
          OUT_DIR)


if __name__ == "__main__":
    main()
