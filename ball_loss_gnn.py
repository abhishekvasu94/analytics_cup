"""EXPERIMENT: a graph network for the probability of losing the ball, against the
tracking GAM of ball_loss_tracking_gam.py on the same possessions.

Sample: the GAM's (ball_loss_tracking_gam.build): every own-half open-play possession
of the 18 matches without pose data. Two targets, both from the GAM's loss rules:
  loss        any loss (the GAM script's target)
  on_ball     a loss whose possession did not end in a pass (dispossessed, lost
              control, out of play, ...): what the notebook uses as p_on_ball in
              P(loss) = p_on_ball + (1 - p_on_ball) sum_j w_j q_j
GAM: logit P = te(x from own goal line, |y|) + s(nearest_m) + s(closing_ms) +
f(n_within_5), the pressure measured PRESSURE_LEAD_S (0.5 s) before the possession
ends and the location where it ends (as in the script).
GNN: the pass GNN's encoder (pass_gnn: attention over every player, a learned bias from
the distance between each pair) on the tracking frame 0.5 s before the possession ends,
positions flipped so the carrier's team attacks +x: every player's position and
velocity (over 0.4 s), teammate / carrier / goalkeeper flags, and for teammates the
pass features of a pass from the carrier to them (pass_gnn.features), so open lanes
and outlets are there to use. Readout: the carrier's node and the mean over all nodes,
one logit per target (trained together).

Scoring: grouped cross-validation, N_FOLDS folds of whole matches; on each fold both
models are fitted on the same training matches (the GNN early-stopped on 2 of them)
and scored on the same held-out possessions: log loss, Brier, AUC, against the base
rate, with 95% intervals for the GNN - GAM difference from resampling whole matches.
Smoothness (the press credit moves one defender at a time): for held-out possessions,
each opponent within 30 m of the carrier is moved 1 m in a random direction (now and
0.4 s earlier, so his velocity is unchanged) and |change| in P(on_ball) is recorded
for both models.

Outputs (outputs/ball_loss_gnn/): ball_loss_gnn_cv_scores.csv,
ball_loss_gnn_smoothness.csv, ball_loss_gnn.pt (fitted on all 18 matches).

    python ball_loss_gnn.py
"""
import json
import math
import time
import warnings

import numpy as np
import polars as pl
import torch
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from torch import nn
from torch.nn import functional as F

import ball_loss_tracking_gam as blg
import pass_gnn as pg

OUT_DIR = pg.OUT_DIR.parent / "ball_loss_gnn"
SEED = 0
TARGETS = ["loss", "on_ball"]
LEAD = round(blg.PRESSURE_LEAD_S * blg.FPS)        # snapshot: frames before the possession ends
N_FOLDS = 6
N_BOOT = 1000
SMOOTH_POSSESSIONS = 300


# --- samples ----------------------------------------------------------------------------
def build():
    """(df, graphs): the GAM's table (with the two targets) and one graph per row, for
    the rows whose carrier is in the tracking frame."""
    df = blg.build().with_columns(on_ball=(pl.col("loss") * (pl.col("end_type") != "pass")).cast(pl.Int8))
    rows, graphs = [], []
    for match_id in df["match_id"].unique().sort():
        d = blg.DATA_DIR / str(match_id)
        meta = json.loads((d / f"{match_id}_match.json").read_text())
        team_of = {p["id"]: p["team_id"] for p in meta["players"]}
        keepers = {p["id"] for p in meta["players"] if p["player_role"]["acronym"] == "GK"}
        side = dict(pl.read_csv(d / f"{match_id}_dynamic_events.csv", infer_schema_length=100_000)
                    .select("event_id", "attacking_side").iter_rows())
        sub = df.filter(pl.col("match_id") == match_id)
        frames = pg.read_frames(d / f"{match_id}_tracking_extrapolated.jsonl",
                                {f - LEAD - k for f in sub["frame_end"] for k in (0, pg.VEL_LAG)})
        for r in sub.iter_rows(named=True):
            t = r["frame_end"] - LEAD
            now, before = frames.get(t), frames.get(t - pg.VEL_LAG, {})
            if not now or r["player_id"] not in now:
                continue
            s = -1.0 if side.get(r["event_id"]) == "right_to_left" else 1.0
            pos = {p: (s * x, s * y) for p, (x, y) in now.items()}
            prev = {p: (s * x, s * y) for p, (x, y) in before.items()}
            g = graph(pos, prev, team_of, keepers, r["player_id"], r["team_id"])
            g.update(match_id=match_id, y=np.array([r[c] for c in TARGETS], np.float32),
                     raw=dict(pos=pos, prev=prev, team_of=team_of, keepers=keepers,
                              carrier=r["player_id"], team=r["team_id"]))
            graphs.append(g)
            rows.append(r)
    return pl.DataFrame(rows), graphs


def graph(pos, prev, team_of, keepers, carrier, team):
    """pass_gnn.make_graph with the carrier as the passer (velocities from `prev`, 0.4 s
    earlier, as in pass_gnn)."""
    vel = {p: tuple(float(np.clip((a - b) / pg.VEL_WINDOW_S, -pg.MAX_SPEED, pg.MAX_SPEED))
                    for a, b in zip(pos[p], prev[p])) if p in prev else (0.0, 0.0) for p in pos}
    return pg.make_graph(pos, vel, team_of, keepers, carrier, team)


def gam_features(pos, prev, team_of, carrier, team, x_end, y_end):
    """blg.FEATURES for one possession: where it ends, and the pressure on the carrier
    in `pos` (closing speed against `prev`)."""
    lag = round(blg.CLOSING_WINDOW_S * blg.FPS)
    press = blg.pressure_at({lag: pos, 0: prev}, lag, carrier, {p for p in pos if team_of.get(p) != team})
    return [x_end + blg.HALF, abs(y_end), press[0], press[1], min(press[2], 3)]


# --- network ----------------------------------------------------------------------------
class LossGNN(nn.Module):
    """pass_gnn's encoder; each node also gets its (scaled) pass features, then a logit
    per target from the carrier's node and the mean over all nodes."""

    def __init__(self, feat_mu, feat_sd):
        super().__init__()
        self.register_buffer("feat_mu", torch.as_tensor(feat_mu, dtype=torch.float32))
        self.register_buffer("feat_sd", torch.as_tensor(feat_sd, dtype=torch.float32))
        n_in = len(pg.NODE_FEATURES) + len(pg.OPTION_FEATURES)
        self.embed = nn.Sequential(nn.Linear(n_in, pg.HIDDEN), nn.GELU(), nn.Linear(pg.HIDDEN, pg.HIDDEN))
        self.edge = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, pg.HEADS * pg.LAYERS))
        self.layers = nn.ModuleList(pg.AttentionLayer() for _ in range(pg.LAYERS))
        self.head = nn.Sequential(nn.Linear(2 * pg.HIDDEN, pg.HIDDEN), nn.GELU(), nn.Dropout(pg.DROPOUT),
                                  nn.Linear(pg.HIDDEN, len(TARGETS)))

    def forward(self, batch):
        xy, mask = batch["xy"], batch["node_mask"]
        d = xy[:, :, None, :] - xy[:, None, :, :]
        bias = self.edge(torch.cat([d / 30.0, d.norm(dim=-1, keepdim=True) / 30.0], -1)).permute(0, 3, 1, 2)
        feats = torch.where(batch["opt"][..., None], (batch["feats"] - self.feat_mu) / self.feat_sd, 0.0)
        h = self.embed(torch.cat([batch["nodes"], feats], -1))
        for i, layer in enumerate(self.layers):
            h = layer(h, bias[:, i * pg.HEADS:(i + 1) * pg.HEADS], mask)
        carrier = h[torch.arange(len(h)), batch["passer"]]
        mean = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        return self.head(torch.cat([carrier, mean], -1))


def _loss(model, batch, y):
    return F.binary_cross_entropy_with_logits(model(batch), y)


def train(graphs, train_idx, val_idx, seed=SEED):
    """LossGNN fitted on graphs[train_idx], early-stopped on graphs[val_idx] (as pass_gnn.train)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr = [graphs[i] for i in train_idx]
    feats = np.concatenate([g["feats"][g["opt"]] for g in tr])
    model = LossGNN(feats.mean(0), feats.std(0) + 1e-6)
    opt = torch.optim.AdamW(model.parameters(), lr=pg.LR, weight_decay=pg.WEIGHT_DECAY)
    val = [graphs[i] for i in val_idx]
    vb, vy = pg.collate(val), torch.from_numpy(np.stack([g["y"] for g in val]))
    best, best_state, waited = float("inf"), None, 0
    for epoch in range(pg.MAX_EPOCHS):
        model.train()
        np.random.shuffle(tr)
        for k in range(0, len(tr), pg.BATCH):
            chunk = tr[k:k + pg.BATCH]
            opt.zero_grad()
            _loss(model, pg.collate(chunk, mirror=True), torch.from_numpy(np.stack([g["y"] for g in chunk]))).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = _loss(model, vb, vy).item()
        if v < best - 1e-4:
            best, best_state, waited = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            waited += 1
            if waited >= pg.PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, epoch + 1


@torch.no_grad()
def predict(model, graphs):
    """(n, len(TARGETS)) probabilities."""
    out = [torch.sigmoid(model(pg.collate(graphs[k:k + 512]))).numpy() for k in range(0, len(graphs), 512)]
    return np.concatenate(out) if out else np.zeros((0, len(TARGETS)))


# --- evaluation -------------------------------------------------------------------------
def fit_gam(X, y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return blg.fit(X, y)


def smoothness(model, gams, graphs, rows, rng):
    """|change| in P(on_ball) for both models when one opponent within 30 m of the
    carrier moves 1 m."""
    k = TARGETS.index("on_ball")
    out = []
    for g, r in zip(graphs, rows):
        raw = g["raw"]
        cx, cy = raw["pos"][raw["carrier"]]
        scenes = [(raw["pos"], raw["prev"])]
        for o, (x, y) in raw["pos"].items():
            if raw["team_of"].get(o) == raw["team"] or math.hypot(x - cx, y - cy) > 30:
                continue
            a = rng.uniform(0, 2 * math.pi)
            dx, dy = math.cos(a), math.sin(a)
            scenes.append(({**raw["pos"], o: (x + dx, y + dy)},
                           {**raw["prev"], o: (raw["prev"][o][0] + dx, raw["prev"][o][1] + dy)} if o in raw["prev"]
                           else raw["prev"]))
        p_gnn = predict(model, [graph(p, q, raw["team_of"], raw["keepers"], raw["carrier"], raw["team"])
                                for p, q in scenes])[:, k]
        X = np.array([gam_features(p, q, raw["team_of"], raw["carrier"], raw["team"], r["x"], r["y"]) for p, q in scenes])
        p_gam = gams["on_ball"].predict_proba(X)
        out += [dict(gnn=abs(p_gnn[i] - p_gnn[0]), gam=abs(p_gam[i] - p_gam[0])) for i in range(1, len(scenes))]
    return pl.DataFrame(out)


def scores(y, p, matches, rng):
    """log loss, Brier, AUC per model, and the GNN - GAM differences with 95% intervals
    from resampling whole matches."""
    clip = lambda v: np.clip(v, 1e-4, 1 - 1e-4)
    rows = [dict(model=m, log_loss=log_loss(y, clip(p[m])), brier=brier_score_loss(y, p[m]),
                 auc=roc_auc_score(y, p[m]) if p[m].std() > 0 else 0.5) for m in p]
    uniq = np.unique(matches)
    idx = {m: np.flatnonzero(matches == m) for m in uniq}
    diffs = {"log_loss": [], "auc": []}
    for _ in range(N_BOOT):
        sel = np.concatenate([idx[m] for m in rng.choice(uniq, len(uniq))])
        ys = y[sel]
        if ys.min() == ys.max():
            continue
        diffs["log_loss"].append(log_loss(ys, clip(p["GNN"][sel])) - log_loss(ys, clip(p["GAM"][sel])))
        diffs["auc"].append(roc_auc_score(ys, p["GNN"][sel]) - roc_auc_score(ys, p["GAM"][sel]))
    diff = {k: (np.percentile(v, 2.5), np.percentile(v, 97.5)) for k, v in diffs.items()}
    return rows, diff


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    df, graphs = build()
    print(f"{len(graphs)} possessions with the carrier tracked, {df['match_id'].n_unique()} matches; "
          f"loss {df['loss'].mean():.1%}, on the ball {df['on_ball'].mean():.1%}; {time.time() - t0:.0f} s", flush=True)
    X = df.select(blg.FEATURES).to_numpy()
    matches = df["match_id"].to_numpy()
    order = sorted(set(matches))
    oof = {t: {"GNN": np.zeros(len(df)), "GAM": np.zeros(len(df)), "base rate": np.zeros(len(df))} for t in TARGETS}
    smooth, rows_all = [], df.to_dicts()
    for k in range(N_FOLDS):
        test_m = set(order[k::N_FOLDS])
        train_m = [m for m in order if m not in test_m]
        val_m = set(train_m[:pg.N_VAL_MATCHES])
        te_ = np.isin(matches, list(test_m))
        tr = [i for i in range(len(df)) if matches[i] not in test_m | val_m]
        va = [i for i in range(len(df)) if matches[i] in val_m]
        t1 = time.time()
        model, epochs = train(graphs, tr, va)
        test_idx = np.flatnonzero(te_)
        p = predict(model, [graphs[i] for i in test_idx])
        gams = {}
        for j, t in enumerate(TARGETS):
            y = df[t].to_numpy()
            gams[t] = fit_gam(X[~te_], y[~te_])
            oof[t]["GNN"][te_] = p[:, j]
            oof[t]["GAM"][te_] = gams[t].predict_proba(X[te_])
            oof[t]["base rate"][te_] = y[~te_].mean()
        pick = rng.choice(test_idx, min(SMOOTH_POSSESSIONS // N_FOLDS, len(test_idx)), replace=False)
        smooth.append(smoothness(model, gams, [graphs[i] for i in pick], [rows_all[i] for i in pick], rng))
        print(f"fold {k + 1}/{N_FOLDS}: {len(tr)} training, {te_.sum()} test, {epochs} epochs, "
              f"{time.time() - t1:.0f} s", flush=True)

    out = []
    pl.Config.set_tbl_width_chars(160)
    for t in TARGETS:
        rows, diff = scores(df[t].to_numpy(), oof[t], matches, rng)
        out += [r | dict(target=t) for r in rows]
        print(f"\ntarget {t} (rate {df[t].mean():.1%}), grouped CV, {N_FOLDS} folds of whole matches:")
        print(pl.DataFrame(rows))
        gnn = next(r for r in rows if r["model"] == "GNN"); gam = next(r for r in rows if r["model"] == "GAM")
        print(f"  GNN - GAM: log loss {gnn['log_loss'] - gam['log_loss']:+.4f} "
              f"[{diff['log_loss'][0]:+.4f}, {diff['log_loss'][1]:+.4f}], AUC {gnn['auc'] - gam['auc']:+.4f} "
              f"[{diff['auc'][0]:+.4f}, {diff['auc'][1]:+.4f}]")
    pl.DataFrame(out).write_csv(OUT_DIR / "ball_loss_gnn_cv_scores.csv")
    smooth = pl.concat(smooth)
    print("\nchange in P(on the ball) when one opponent within 30 m moves 1 m:")
    print(smooth.select(pl.len().alias("moves"), *[pl.col(c).quantile(q).alias(f"{c}_p{int(100 * q)}")
                                                    for c in ("gnn", "gam") for q in (0.5, 0.95, 0.99)]))
    smooth.write_csv(OUT_DIR / "ball_loss_gnn_smoothness.csv")

    val_m = set(order[:pg.N_VAL_MATCHES])
    model, epochs = train(graphs, [i for i in range(len(df)) if matches[i] not in val_m],
                          [i for i in range(len(df)) if matches[i] in val_m])
    torch.save(dict(state=model.state_dict(), targets=TARGETS, node_features=pg.NODE_FEATURES,
                    option_features=pg.OPTION_FEATURES), OUT_DIR / "ball_loss_gnn.pt")
    print(f"final model: {epochs} epochs; wrote to {OUT_DIR}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
