"""
This contains the code to train the ball loss GNN.

For every frame of player possession, the network is trained to predict two
outcomes

1. Whether the player in possession loses the ball (either by being dispossessed,
by clearing the ball, or by the ball going out of play: common.OUT_OF_PLAY) within the next
WINDOW_S seconds

2. Whether the player in possession releases the ball in the next WINDOW_S seconds

The training code is in bin/train_ball_loss_gnn.py.
"""
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from torch import nn
from torch.nn import functional as F

from tracking_gnn import gnn_common as common

TARGETS = ["release", "on_ball"]
RELEASE_ENDS = ["pass", "shot"]                    # possession ends that count as releasing the ball
WINDOW_S = 1.0                                     # released / dispossessed within this long of the snapshot
LEAD = round(WINDOW_S * common.FPS)                    # ... in frames
DROP_AFTER = ["goal_for", "goal_against", "penalty_for", "corner_for", "goal_kick_against"]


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
    """Own-half open-play possessions of the 18 matches without pose data (not the last of a
    period, not a restart, not followed by a DROP_AFTER interruption); dispossessed = 1 if
    SkillCorner ends it as `possession_loss` or `clearance`, or it is followed by an
    interruption in common.OUT_OF_PLAY (the same list the pass GNN uses)."""
    df = pl.concat([load_match(d) for d in sorted(common.matches_dir().iterdir())
                    if d.is_dir() and int(d.name) not in common.POSE_MATCHES])
    interruption = pl.col("game_interruption_after")
    return (df.filter(pl.col("x_end") <= 0,                                # own half (event coordinates attack +x)
                      pl.col("next_team").is_not_null(),
                      ~pl.col("from_set_piece"),
                      ~interruption.is_in(DROP_AFTER).fill_null(False))
            .with_columns(dispossessed=(pl.col("end_type").is_in(["possession_loss", "clearance"])
                                        | interruption.is_in(common.OUT_OF_PLAY).fill_null(False)).cast(pl.Int8)))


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
        d = common.matches_dir() / str(match_id)
        meta = json.loads((d / f"{match_id}_match.json").read_text())

        team_of = {p["id"]: p["team_id"] for p in meta["players"]}
        keepers = {p["id"] for p in meta["players"] if p["player_role"]["acronym"] == "GK"}
        side = dict(pl.read_csv(d / f"{match_id}_dynamic_events.csv", infer_schema_length=100_000)
                    .select("event_id", "attacking_side").iter_rows())
        sub = df.filter(pl.col("match_id") == match_id)

        # The snapshot frames of each possession: one every WINDOW_S back from its end (windows())
        snaps = {r["event_id"]: windows(r["frame_start"], r["frame_end"]) for r in sub.iter_rows(named=True)}

        # Tracking frames to read: every snapshot, and the frame VEL_LAG before it (for velocities)
        wanted = set()
        for ts in snaps.values():
            for t in ts:
                wanted |= {t, t - common.VEL_LAG}
        frames = common.read_frames(d / f"{match_id}_tracking_extrapolated.jsonl", wanted)

        for r in sub.iter_rows(named=True):
            s = -1.0 if side.get(r["event_id"]) == "right_to_left" else 1.0
            for k, t in enumerate(snaps[r["event_id"]], 1):

                # Get current frame and the frame 0.4 s before
                now, before = frames.get(t), frames.get(t - common.VEL_LAG, {})
                if not now or r["player_id"] not in now:
                    continue

                # Flip co-ordinates if necessary
                pos = {p: (s * x, s * y) for p, (x, y) in now.items()}
                prev = {p: (s * x, s * y) for p, (x, y) in before.items()}

                row = dict(match_id=match_id, event_id=r["event_id"], window=k, frame=t,
                           release=int(k == 1 and r["end_type"] in RELEASE_ENDS),
                           on_ball=int(k == 1 and r["dispossessed"] == 1))
                g = graph(pos, prev, team_of, keepers, r["player_id"], r["team_id"])
                g.update(match_id=match_id, y=np.array([row[c] for c in TARGETS], np.float32))
                graphs.append(g)
                rows.append(row)
    return pl.DataFrame(rows), graphs


def graph(pos, prev, team_of, keepers, carrier, team):
    """gnn_common.make_graph with the carrier as the passer (velocities from `prev`, the
    positions 0.4 s earlier, as in pass_gnn)."""
    vel = {p: tuple(float(np.clip((a - b) / common.VEL_WINDOW_S, -common.MAX_SPEED, common.MAX_SPEED))
                    for a, b in zip(pos[p], prev[p])) if p in prev else (0.0, 0.0) for p in pos}
    return common.make_graph(pos, vel, team_of, keepers, carrier, team)


# --- network ----------------------------------------------------------------------------
class LossGNN(nn.Module):
    """The pass GNN's encoder (gnn_common.AttentionLayer), then a logit per target from the
    carrier's node and the mean over all nodes."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(len(common.NODE_FEATURES), common.HIDDEN), nn.GELU(),
                                   nn.Linear(common.HIDDEN, common.HIDDEN))
        self.edge = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, common.HEADS * common.LAYERS))
        self.layers = nn.ModuleList(common.AttentionLayer() for _ in range(common.LAYERS))
        self.head = nn.Sequential(nn.Linear(2 * common.HIDDEN, common.HIDDEN), nn.GELU(), nn.Dropout(common.DROPOUT),
                                  nn.Linear(common.HIDDEN, len(TARGETS)))

    def forward(self, batch):
        xy, mask = batch["xy"], batch["node_mask"]
        d = xy[:, :, None, :] - xy[:, None, :, :]
        pair = torch.cat([d, d.norm(dim=-1, keepdim=True)], -1) / common.DISTANCE_SCALE_M
        bias = self.edge(pair).permute(0, 3, 1, 2)
        h = self.embed(batch["nodes"])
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


def train(graphs, train_idx, val_idx, seed=0):
    """(model, n_epochs): a LossGNN fitted on graphs[train_idx], early-stopped on
    graphs[val_idx] (as pass_gnn.train), and the number of epochs it ran."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr = [graphs[i] for i in train_idx]
    model = LossGNN()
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
def scores(y, p):
    """log loss, Brier, AUC per model."""
    clip = lambda v: np.clip(v, 1e-4, 1 - 1e-4)
    return [dict(model=m, log_loss=log_loss(y, clip(p[m])), brier=brier_score_loss(y, p[m]),
                 auc=roc_auc_score(y, p[m]) if p[m].std() > 0 else 0.5) for m in p]
