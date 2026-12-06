"""
This contains the code to train the pass GNN.

For every open-play pass, the network is trained on the frame SNAPSHOT_LAG frames
before the pass to predict, for each teammate of the passer,

1. Whether the pass goes to him
2. Whether a pass to him fails (it is lost, or he loses the ball within
RECEIVER_WINDOW_S seconds)

The training code is in bin/train_pass_gnn.py.
"""
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from torch import nn
from torch.nn import functional as F

from tracking_gnn import gnn_common as common    # shared with ball_loss_gnn.py

RECEIVER_WINDOW_S = 1.5     # a receiver losing the ball this soon counts against the pass
SNAPSHOT_LAG = 5            # frames before frame_end at which the graph is taken


# --- passes ---------------------------------------------------------------------------
def load_passes(match_dir: Path, own_half_only=True) -> pl.DataFrame:
    """Open-play passes of one match (own half only, unless not `own_half_only`):
    release frame, passer, intended receiver, outcome and the attacking direction."""
    match_id = int(match_dir.name)
    ev = pl.read_csv(match_dir / f"{match_id}_dynamic_events.csv", infer_schema_length=100_000)

    # Only selecting frames where a player was in possession of the ball
    pp = ev.filter(pl.col("event_type") == "player_possession").sort("frame_start")

    # Identifies the restart possession itself: the one straight after a dead ball, or the
    # first of the period (the kick-off, which has no game_interruption_before). Only that
    # possession is dropped; the open play that follows it is kept.
    restart = pl.col("game_interruption_before").is_not_null()
    kick_off = pl.col("team_id").shift(1).over("period").is_null()
    pp = pp.with_columns(from_set_piece=restart | kick_off)

    nxt = lambda c: pl.col(c).shift(-1).over("period")

    # Possession is lost if the next possession belongs to the opponent or the ball has gone out of play
    # under the defined conditions
    lost = ((pl.col("team_id").shift(-1).over("period") != pl.col("team_id"))
            | pl.col("game_interruption_after").is_in(common.OUT_OF_PLAY).fill_null(False)
            | (pl.col("end_type") == "possession_loss"))
    pp = pp.with_columns(lost=lost, has_next=pl.col("team_id").shift(-1).over("period").is_not_null())

    # Another ball loss condition is added where a team mate a player passes the ball to almost immediately loses possession
    quick_loss = (nxt("lost") & ((nxt("frame_end") - nxt("frame_start")) <= RECEIVER_WINDOW_S * common.FPS)).fill_null(False)

    pp = pp.with_columns(pass_failed=((pl.col("pass_outcome") != "successful").fill_null(True) | pl.col("lost")
                                      | ((nxt("team_id") == pl.col("team_id")) & quick_loss)).cast(pl.Int8))

    return (pp.filter(pl.col("end_type") == "pass", pl.col("player_targeted_id").is_not_null(),
                      (pl.col("x_end") <= 0) | (not own_half_only), ~pl.col("from_set_piece"), pl.col("has_next"))
            .select(pl.lit(match_id).alias("match_id"), "event_id", "frame_end", "player_id", "team_id",
                    pl.col("player_targeted_id").cast(pl.Int64).alias("target_id"), "pass_outcome",
                    "pass_failed", own_half=pl.col("x_end") <= 0,
                    flip=pl.col("attacking_side") == "right_to_left"))


# --- graphs ---------------------------------------------------------------------------
def load_match(match_dir: Path) -> list:
    """One sample per open-play pass of the match (whole pitch)."""
    match_id = int(match_dir.name)
    meta = json.loads((match_dir / f"{match_id}_match.json").read_text())
    team_of = {p["id"]: p["team_id"] for p in meta["players"]}
    keepers = {p["id"] for p in meta["players"] if p["player_role"]["acronym"] == "GK"}
    passes = load_passes(match_dir, own_half_only=False)
    # the snapshot frames, and the frames VEL_LAG before them (for velocities)
    frames = common.read_frames(match_dir / f"{match_id}_tracking_extrapolated.jsonl",
                             {f - SNAPSHOT_LAG - k for f in passes["frame_end"] for k in (0, common.VEL_LAG)})
    out = []
    for r in passes.iter_rows(named=True):
        t = r["frame_end"] - SNAPSHOT_LAG
        now, before = frames.get(t), frames.get(t - common.VEL_LAG, {})
        if not now or r["player_id"] not in now or r["target_id"] not in now:
            continue
        s = -1.0 if r["flip"] else 1.0
        pos = {p: (s * x, s * y) for p, (x, y) in now.items()}
        vel = {p: tuple(float(np.clip(s * (a - b) / common.VEL_WINDOW_S, -common.MAX_SPEED, common.MAX_SPEED))
                        for a, b in zip(now[p], before[p])) if p in before else (0.0, 0.0) for p in now}
        g = common.make_graph(pos, vel, team_of, keepers, r["player_id"], r["team_id"])
        if r["target_id"] not in g["ids"]:
            continue
        g.update(match_id=match_id, event_id=r["event_id"], target=g["ids"].index(r["target_id"]),
                 failed=int(r["pass_failed"]), own_half=bool(r["own_half"]))
        out.append(g)
    return out


def build() -> list:
    return [g for d in sorted(common.matches_dir().iterdir())
            if d.is_dir() and int(d.name) not in common.POSE_MATCHES for g in load_match(d)]


# --- network --------------------------------------------------------------------------
class PassGNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(len(common.NODE_FEATURES), common.HIDDEN), nn.GELU(),
                                   nn.Linear(common.HIDDEN, common.HIDDEN))
        self.edge = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, common.HEADS * common.LAYERS))
        self.layers = nn.ModuleList(common.AttentionLayer() for _ in range(common.LAYERS))
        self.head = nn.Sequential(nn.Linear(2 * common.HIDDEN, common.HIDDEN), nn.GELU(),
                                  nn.Dropout(common.DROPOUT), nn.Linear(common.HIDDEN, 2))

    def forward(self, batch):
        """(choice logits, failure logits), each (batch, MAX_N); choice logits are -inf
        for everyone who is not an option."""
        xy, node_mask = batch["xy"], batch["node_mask"]
        d = xy[:, :, None, :] - xy[:, None, :, :]
        pair = torch.cat([d, d.norm(dim=-1, keepdim=True)], -1) / common.DISTANCE_SCALE_M
        bias = self.edge(pair).permute(0, 3, 1, 2)                       # (b, heads*layers, n, n)
        h = self.embed(batch["nodes"])
        for i, layer in enumerate(self.layers):
            h = layer(h, bias[:, i * common.HEADS:(i + 1) * common.HEADS], node_mask)
        passer = h[torch.arange(len(h)), batch["passer"]][:, None, :].expand_as(h)
        out = self.head(torch.cat([h, passer], -1))
        return out[..., 0].masked_fill(~batch["opt"], float("-inf")), out[..., 1]


def _loss(model, batch):
    choice, fail = model(batch)
    idx = torch.arange(len(choice))
    return (F.cross_entropy(choice, batch["target"])
            + F.binary_cross_entropy_with_logits(fail[idx, batch["target"]], batch["failed"]))


def train(samples, train_idx, val_idx, seed=0):
    """(model, n_epochs): a PassGNN fitted on samples[train_idx], early-stopped on
    samples[val_idx], and the number of epochs it ran."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr = [samples[i] for i in train_idx]
    model = PassGNN()
    opt = torch.optim.AdamW(model.parameters(), lr=common.LR, weight_decay=common.WEIGHT_DECAY)
    val = common.collate([samples[i] for i in val_idx])
    best, best_state, waited = float("inf"), None, 0
    for epoch in range(common.MAX_EPOCHS):
        model.train()
        np.random.shuffle(tr)
        for k in range(0, len(tr), common.BATCH):
            opt.zero_grad()
            _loss(model, common.collate(tr[k:k + common.BATCH], mirror=True)).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = _loss(model, val).item()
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
    """(w, q) per graph: arrays over its options, in node order."""
    out = []
    for k in range(0, len(graphs), 512):
        chunk = graphs[k:k + 512]
        choice, fail = model(common.collate(chunk))
        w, q = choice.softmax(-1).numpy(), torch.sigmoid(fail).numpy()
        out += [(w[i, :len(g["ids"])][g["opt"]], q[i, :len(g["ids"])][g["opt"]]) for i, g in enumerate(chunk)]
    return out


# --- evaluation -----------------------------------------------------------------------
def _choice_scores(name, p_chosen, top1):
    return dict(model=name, task="choice", log_loss=float(-np.log(np.clip(p_chosen, 1e-6, 1)).mean()),
                top1=float(np.mean(top1)), brier=None, auc=None)


def _outcome_scores(name, y, p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return dict(model=name, task="outcome", log_loss=log_loss(y, p), top1=None,
                brier=brier_score_loss(y, p), auc=roc_auc_score(y, p))


def cross_validate(samples, n_folds, seed=0):
    """Scores (choice and outcome) of grouped CV over matches, `n_folds` folds of whole
    matches, scored on the held-out own-half passes; `seed` for training."""
    matches = sorted({g["match_id"] for g in samples})
    res = {k: [] for k in ("p", "top1", "y", "q")}
    for k in range(n_folds):
        test_m = set(matches[k::n_folds])
        train_m = [m for m in matches if m not in test_m]
        val_m = set(train_m[:common.N_VAL_MATCHES])
        tr = [i for i, g in enumerate(samples) if g["match_id"] not in test_m | val_m]
        va = [i for i, g in enumerate(samples) if g["match_id"] in val_m]
        t0 = time.time()
        model, epochs = train(samples, tr, va, seed)
        test = [g for g in samples if g["match_id"] in test_m and g["own_half"]]
        for g, (w, q) in zip(test, predict(model, test)):
            ti = list(np.flatnonzero(g["opt"])).index(g["target"])
            res["p"].append(w[ti]); res["top1"].append(int(np.argmax(w) == ti))
            res["y"].append(g["failed"]); res["q"].append(q[ti])
        print(f"fold {k + 1}/{n_folds}: {len(tr)} training graphs, {len(test)} test passes, "
              f"{epochs} epochs, {time.time() - t0:.0f} s", flush=True)
    return pl.DataFrame([_choice_scores("GNN", np.array(res["p"]), res["top1"]),
                         _outcome_scores("GNN", np.array(res["y"]), np.array(res["q"]))])
