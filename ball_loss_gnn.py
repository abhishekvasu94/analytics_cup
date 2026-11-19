"""A graph network for what the player on the ball does in the next WINDOW_S (0.5 s):
whether he releases the ball (passes it), and, if he keeps it, whether he loses it.

Possessions (possessions()): every SkillCorner `player_possession` that ends in the
team's own half, from the 18 matches without pose data. Dropped: the last possession of
each period (no next possession), possessions followed by a goal or penalty
(DROP_AFTER), and the restart possessions: the one straight after a dead ball and the
kick-off (the open play that follows them is kept).
Windows (build()): each possession is cut into WINDOW_S windows, anchored at its end
and stepping back while the player has the ball (snapshots at frame_end - WINDOW_S,
frame_end - 2 WINDOW_S, ... not before frame_start); a possession shorter than
WINDOW_S (a one-touch pass, a first touch lost) keeps its one window, which starts
before he has the ball.
Targets, one logit each:
  release  1 for the last window of a possession that ends in a pass or a shot (RELEASE_ENDS),
           whatever happens to the pass (an interception is the pass GNN's q_j); 0 otherwise
           ("keep": he still has it, is dispossessed or clears it, or wins a foul)
  on_ball  P(lose it | keep): 1 for the last window of a possession that ends as
           `possession_loss` (closed down and dispossessed / lost control, whoever recovers
           the loose ball) or `clearance`; trained and scored on keep windows only
The notebook combines them with the pass GNN (w_j, q_j: P(pass to j), P(it fails)) as
  P(loss in the next 0.5 s) = (1 - release) * on_ball + release * sum_j w_j q_j.
GNN: the pass GNN's encoder (gnn_common: attention over every player, a learned bias from
the distance between each pair) on the tracking frame at the start of the window,
positions flipped so the carrier's team attacks +x: every player's position,
velocity (over 0.4 s) and acceleration (the change in velocity over the last 0.4 s, from
the frames 0.4 s and 0.8 s earlier: gnn_common.accelerations), teammate / carrier /
goalkeeper flags (common.NODE_FEATURES), and for teammates the
pass features of a pass from the carrier to them (gnn_common.features), so open lanes
and outlets are there to use (none when common.USE_OPTION_FEATURES is False). Readout: the carrier's node and the mean over all nodes,
one logit per target.

Scoring: grouped cross-validation, N_FOLDS folds of whole matches (early-stopped on 2
of the training matches), scored on the held-out windows (on_ball on the keep windows):
log loss, Brier, AUC, against the base rate.
Smoothness (the press credit moves one defender at a time): for held-out windows,
each opponent within 30 m of the carrier is moved 1 m in a random direction (now, 0.4 s
and 0.8 s earlier, so his velocity and acceleration are unchanged) and |change| in
P(on_ball) is recorded.

Outputs (outputs/ball_loss_gnn/): ball_loss_gnn_cv_scores.csv,
ball_loss_gnn_smoothness.csv, ball_loss_gnn.pt (fitted on all 18 matches); without the
option features each name ends in common.CKPT_TAG (_nofeat).

    python ball_loss_gnn.py
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from torch import nn
from torch.nn import functional as F

import gnn_common as common

OUT_DIR = Path(__file__).resolve().parent / "outputs" / "ball_loss_gnn"
SEED = 0
TARGETS = ["release", "on_ball"]
RELEASE_ENDS = ["pass", "shot"]                    # possession ends that count as releasing the ball
WINDOW_S = 0.5                                     # released / dispossessed within this long of the snapshot
LEAD = round(WINDOW_S * common.FPS)                    # ... in frames
DROP_AFTER = ["goal_for", "goal_against", "penalty_for", "corner_for", "goal_kick_against"]
N_FOLDS = 6
SMOOTH_WINDOWS = 300


# --- possessions and losses -------------------------------------------------------------
def load_match(match_dir: Path) -> pl.DataFrame:
    """The match's player possessions, with the next possession's team and whether it
    came from a set piece."""
    match_id = int(match_dir.name)
    ev = pl.read_csv(match_dir / f"{match_id}_dynamic_events.csv", infer_schema_length=100_000)
    pp = (ev.filter(pl.col("event_type") == "player_possession")
          .sort("frame_start")
          .with_columns(next_team=pl.col("team_id").shift(-1).over("period")))

    # The restart possession itself: the one straight after a dead ball, or the first of
    # the period (the kick-off, which has no game_interruption_before), as in
    # pass_gnn.load_passes. Only that possession is dropped; the open play after it is kept.

    restart = pl.col("game_interruption_before").is_not_null()
    kick_off = pl.col("team_id").shift(1).over("period").is_null()
    pp = pp.with_columns(from_set_piece=restart | kick_off)
    return pp.select(pl.lit(match_id).alias("match_id"), "event_id", "period", "frame_start", "frame_end",
                     "player_id", "team_id", "next_team", "end_type",
                     "game_interruption_after", "from_set_piece", "x_end")


def possessions() -> pl.DataFrame:
    """Own-half open-play possessions; dispossessed = 1 if SkillCorner ends it as
    `possession_loss`."""
    df = pl.concat([load_match(d) for d in sorted(common.DATA_DIR.iterdir())
                    if d.is_dir() and int(d.name) not in common.POSE_MATCHES])
    interruption = pl.col("game_interruption_after")
    return (df.filter(pl.col("x_end") <= 0,                                # own half (event coordinates attack +x)
                      pl.col("next_team").is_not_null(),
                      ~pl.col("from_set_piece"),
                      ~interruption.is_in(DROP_AFTER).fill_null(False))
            .with_columns(dispossessed=(pl.col("end_type").is_in(["possession_loss", "clearance"])).cast(pl.Int8)))


def windows(frame_start, frame_end):
    """Snapshot frames of a possession's WINDOW_S windows, last window first: frame_end -
    LEAD, frame_end - 2 LEAD, ... not before frame_start, but always the first one."""
    return [frame_end - LEAD * k for k in range(1, max(1, (frame_end - frame_start) // LEAD) + 1)]


# --- samples ----------------------------------------------------------------------------
def build():
    """(df, graphs): one row and one graph per window (windows()) of every possession,
    for the windows whose carrier is in the tracking frame; release = 1 only for the last
    window of a possession that ends in a pass or shot, on_ball = 1 only for the last
    window of one that ends dispossessed."""
    df = possessions()
    rows, graphs = [], []
    for match_id in df["match_id"].unique().sort():
        d = common.DATA_DIR / str(match_id)
        meta = json.loads((d / f"{match_id}_match.json").read_text())

        team_of = {p["id"]: p["team_id"] for p in meta["players"]}
        keepers = {p["id"] for p in meta["players"] if p["player_role"]["acronym"] == "GK"}
        side = dict(pl.read_csv(d / f"{match_id}_dynamic_events.csv", infer_schema_length=100_000)
                    .select("event_id", "attacking_side").iter_rows())
        sub = df.filter(pl.col("match_id") == match_id)

        # Identify frames corresponding to every 0.5s in a possession sequence
        snaps = {r["event_id"]: windows(r["frame_start"], r["frame_end"]) for r in sub.iter_rows(named=True)}

        # Tracking frames to read: every 0.5s snapshot, and the frames VEL_LAG and 2 VEL_LAG
        # before it (for velocities and accelerations)
        wanted = set()
        for ts in snaps.values():
            for t in ts:
                wanted |= {t, t - common.VEL_LAG, t - 2 * common.VEL_LAG}
        frames = common.read_frames(d / f"{match_id}_tracking_extrapolated.jsonl", wanted)

        for r in sub.iter_rows(named=True):
            s = -1.0 if side.get(r["event_id"]) == "right_to_left" else 1.0
            for k, t in enumerate(snaps[r["event_id"]], 1):

                # Get current frame and the frames 0.4 s and 0.8 s before
                now, before = frames.get(t), frames.get(t - common.VEL_LAG, {})
                before2 = frames.get(t - 2 * common.VEL_LAG, {})
                if not now or r["player_id"] not in now:
                    continue

                # Flip co-ordinates if necessary
                pos = {p: (s * x, s * y) for p, (x, y) in now.items()}
                prev = {p: (s * x, s * y) for p, (x, y) in before.items()}
                prev2 = {p: (s * x, s * y) for p, (x, y) in before2.items()}

                row = dict(match_id=match_id, event_id=r["event_id"], window=k, frame=t,
                           release=int(k == 1 and r["end_type"] in RELEASE_ENDS),
                           on_ball=int(k == 1 and r["dispossessed"] == 1))
                g = graph(pos, prev, prev2, team_of, keepers, r["player_id"], r["team_id"])
                g.update(match_id=match_id, y=np.array([row[c] for c in TARGETS], np.float32),
                         raw=dict(pos=pos, prev=prev, prev2=prev2, team_of=team_of, keepers=keepers,
                                  carrier=r["player_id"], team=r["team_id"]))
                graphs.append(g)
                rows.append(row)
    return pl.DataFrame(rows), graphs


def graph(pos, prev, prev2, team_of, keepers, carrier, team):
    """gnn_common.make_graph with the carrier as the passer (velocities from `prev`, 0.4 s
    earlier, as in pass_gnn; accelerations also from `prev2`, 0.8 s earlier)."""
    vel = {p: tuple(float(np.clip((a - b) / common.VEL_WINDOW_S, -common.MAX_SPEED, common.MAX_SPEED))
                    for a, b in zip(pos[p], prev[p])) if p in prev else (0.0, 0.0) for p in pos}
    return common.make_graph(pos, vel, team_of, keepers, carrier, team, prev, prev2)


# --- network ----------------------------------------------------------------------------
class LossGNN(nn.Module):
    """The pass GNN's encoder (gnn_common.AttentionLayer); each node also gets its (scaled) pass features, then a logit
    per target from the carrier's node and the mean over all nodes."""

    def __init__(self, feat_mu, feat_sd, node_features=None):
        """node_features: the node columns (default common.NODE_FEATURES; a checkpoint's own
        list to load one trained without acceleration)."""
        super().__init__()
        self.register_buffer("feat_mu", torch.as_tensor(feat_mu, dtype=torch.float32))
        self.register_buffer("feat_sd", torch.as_tensor(feat_sd, dtype=torch.float32))
        n_in = len(node_features or common.NODE_FEATURES) + len(feat_mu)   # feat_mu: one per option feature
        self.embed = nn.Sequential(nn.Linear(n_in, common.HIDDEN), nn.GELU(), nn.Linear(common.HIDDEN, common.HIDDEN))
        self.edge = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, common.HEADS * common.LAYERS))
        self.layers = nn.ModuleList(common.AttentionLayer() for _ in range(common.LAYERS))
        self.head = nn.Sequential(nn.Linear(2 * common.HIDDEN, common.HIDDEN), nn.GELU(), nn.Dropout(common.DROPOUT),
                                  nn.Linear(common.HIDDEN, len(TARGETS)))

    def forward(self, batch):
        xy, mask = batch["xy"], batch["node_mask"]
        d = xy[:, :, None, :] - xy[:, None, :, :]
        bias = self.edge(torch.cat([d / 30.0, d.norm(dim=-1, keepdim=True) / 30.0], -1)).permute(0, 3, 1, 2)
        feats = torch.where(batch["opt"][..., None], (batch["feats"] - self.feat_mu) / self.feat_sd, 0.0)
        h = self.embed(torch.cat([batch["nodes"], feats], -1))
        for i, layer in enumerate(self.layers):
            h = layer(h, bias[:, i * common.HEADS:(i + 1) * common.HEADS], mask)
        carrier = h[torch.arange(len(h)), batch["passer"]]
        mean = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        return self.head(torch.cat([carrier, mean], -1))


def _loss(model, batch, y):
    """release on every window + on_ball on the keep windows only (P(lose it | keep))."""
    out = model(batch)
    r, d = TARGETS.index("release"), TARGETS.index("on_ball")
    keep = y[:, r] == 0
    return (F.binary_cross_entropy_with_logits(out[:, r], y[:, r])
            + F.binary_cross_entropy_with_logits(out[keep, d], y[keep, d]))


def train(graphs, train_idx, val_idx, seed=SEED):
    """LossGNN fitted on graphs[train_idx], early-stopped on graphs[val_idx] (as pass_gnn.train)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr = [graphs[i] for i in train_idx]
    feats = np.concatenate([g["feats"][g["opt"]] for g in tr])
    model = LossGNN(feats.mean(0), feats.std(0) + 1e-6)
    opt = torch.optim.AdamW(model.parameters(), lr=common.LR, weight_decay=common.WEIGHT_DECAY)
    val = [graphs[i] for i in val_idx]
    vb, vy = common.collate(val), torch.from_numpy(np.stack([g["y"] for g in val]))
    best, best_state, waited = float("inf"), None, 0
    for epoch in range(common.MAX_EPOCHS):
        model.train()
        np.random.shuffle(tr)
        for k in range(0, len(tr), common.BATCH):
            chunk = tr[k:k + common.BATCH]
            opt.zero_grad()
            _loss(model, common.collate(chunk, mirror=True), torch.from_numpy(np.stack([g["y"] for g in chunk]))).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = _loss(model, vb, vy).item()
        if v < best - 1e-4:
            best, best_state, waited = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            waited += 1
            if waited >= common.PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, epoch + 1


@torch.no_grad()
def predict(model, graphs):
    """(n, len(TARGETS)) probabilities."""
    out = [torch.sigmoid(model(common.collate(graphs[k:k + 512]))).numpy() for k in range(0, len(graphs), 512)]
    return np.concatenate(out) if out else np.zeros((0, len(TARGETS)))


# --- evaluation -------------------------------------------------------------------------
def smoothness(model, graphs, rng):
    """|change| in P(on_ball) when one opponent within 30 m of the carrier moves 1 m."""
    k = TARGETS.index("on_ball")
    out = []
    for g in graphs:
        raw = g["raw"]
        cx, cy = raw["pos"][raw["carrier"]]
        frames = (raw["pos"], raw["prev"], raw["prev2"])
        scenes = [frames]
        for o, (x, y) in raw["pos"].items():
            if raw["team_of"].get(o) == raw["team"] or math.hypot(x - cx, y - cy) > 30:
                continue
            a = rng.uniform(0, 2 * math.pi)
            dx, dy = math.cos(a), math.sin(a)
            scenes.append(tuple({**fr, o: (fr[o][0] + dx, fr[o][1] + dy)} if o in fr else fr for fr in frames))
        p_gnn = predict(model, [graph(p, q, q2, raw["team_of"], raw["keepers"], raw["carrier"], raw["team"])
                                for p, q, q2 in scenes])[:, k]
        out += [dict(gnn=abs(p_gnn[i] - p_gnn[0])) for i in range(1, len(scenes))]
    return pl.DataFrame(out)


def scores(y, p):
    """log loss, Brier, AUC per model."""
    clip = lambda v: np.clip(v, 1e-4, 1 - 1e-4)
    return [dict(model=m, log_loss=log_loss(y, clip(p[m])), brier=brier_score_loss(y, p[m]),
                 auc=roc_auc_score(y, p[m]) if p[m].std() > 0 else 0.5) for m in p]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    df, graphs = build()
    print(f"{len(graphs)} windows with the carrier tracked ({df.select('match_id', 'event_id').n_unique()} possessions, "
          f"{df['match_id'].n_unique()} matches); released {df['release'].mean():.1%} of windows, dispossessed "
          f"{df['on_ball'].mean():.1%} ({df.filter(pl.col('release') == 0)['on_ball'].mean():.1%} of keep windows); "
          f"{time.time() - t0:.0f} s", flush=True)
    matches = df["match_id"].to_numpy()
    keep = df["release"].to_numpy() == 0
    scored = {t: keep if t == "on_ball" else np.ones(len(df), bool) for t in TARGETS}   # on_ball is P(. | keep)
    order = sorted(set(matches))
    oof = {t: {"GNN": np.zeros(len(df)), "base rate": np.zeros(len(df))} for t in TARGETS}
    smooth = []
    for k in range(N_FOLDS):
        test_m = set(order[k::N_FOLDS])
        train_m = [m for m in order if m not in test_m]
        val_m = set(train_m[:common.N_VAL_MATCHES])
        te_ = np.isin(matches, list(test_m))
        tr = [i for i in range(len(df)) if matches[i] not in test_m | val_m]
        va = [i for i in range(len(df)) if matches[i] in val_m]
        t1 = time.time()
        model, epochs = train(graphs, tr, va)
        test_idx = np.flatnonzero(te_)
        p = predict(model, [graphs[i] for i in test_idx])
        for j, t in enumerate(TARGETS):
            y = df[t].to_numpy()
            oof[t]["GNN"][te_] = p[:, j]
            oof[t]["base rate"][te_] = y[~te_ & scored[t]].mean()
        pick = rng.choice(test_idx, min(SMOOTH_WINDOWS // N_FOLDS, len(test_idx)), replace=False)
        smooth.append(smoothness(model, [graphs[i] for i in pick], rng))
        print(f"fold {k + 1}/{N_FOLDS}: {len(tr)} training, {te_.sum()} test, {epochs} epochs, "
              f"{time.time() - t1:.0f} s", flush=True)

    out = []
    pl.Config.set_tbl_width_chars(160)
    for t in TARGETS:
        s = scored[t]
        rows = scores(df[t].to_numpy()[s], {m: v[s] for m, v in oof[t].items()})
        out += [r | dict(target=t) for r in rows]
        print(f"\ntarget {t} (rate {df[t].to_numpy()[s].mean():.1%} of the {s.sum()} windows it is scored on), "
              f"grouped CV, {N_FOLDS} folds of whole matches:")
        print(pl.DataFrame(rows))
    pl.DataFrame(out).write_csv(OUT_DIR / f"ball_loss_gnn_cv_scores{common.CKPT_TAG}.csv")
    smooth = pl.concat(smooth)
    print("\nchange in P(on the ball) when one opponent within 30 m moves 1 m:")
    print(smooth.select(pl.len().alias("moves"), *[pl.col("gnn").quantile(q).alias(f"gnn_p{int(100 * q)}")
                                                    for q in (0.5, 0.95, 0.99)]))
    smooth.write_csv(OUT_DIR / f"ball_loss_gnn_smoothness{common.CKPT_TAG}.csv")

    val_m = set(order[:common.N_VAL_MATCHES])
    model, epochs = train(graphs, [i for i in range(len(df)) if matches[i] not in val_m],
                          [i for i in range(len(df)) if matches[i] in val_m])
    torch.save(dict(state=model.state_dict(), targets=TARGETS, node_features=common.NODE_FEATURES,
                    option_features=common.OPTION_FEATURES), OUT_DIR / f"ball_loss_gnn{common.CKPT_TAG}.pt")
    print(f"final model: {epochs} epochs; option features {'on' if common.USE_OPTION_FEATURES else 'off'}; "
          f"wrote to {OUT_DIR}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
