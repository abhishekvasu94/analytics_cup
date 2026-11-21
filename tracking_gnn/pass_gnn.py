"""A graph attention network for pass destination and pass outcome: for the player on
the ball, P(he passes to teammate j) and P(a pass to j fails).

One graph per pass, SNAPSHOT_LAG frames (0.5 s) before the possession ends: frame_end is
the release (the ball is within 1.5 m of the passer at frame_end for 78% of passes), and
by then the receiver's and the defenders' velocities over the last 0.4 s already react
to the pass. On two folds the choice log
loss was 1.15 at frame_end, 1.32 at 0.5 s before, 1.55 at frame_end without
velocities, so part of the gain at frame_end was the pass itself; 0.5 s before is also
the ball-loss GAM's convention. A node for every player on the pitch,
positions flipped so the passer's team attacks +x, every node attending to every
other (a complete graph, so attention plays the role of message passing).
  node features   x, y, vx, vy (velocity over the last 0.4 s), teammate of the passer,
                  passer, goalkeeper, distance to the passer, ax, ay (acceleration: the
                  change in velocity over the last 0.4 s, from the frames 0.4 s and 0.8 s
                  earlier). In grouped CV without option features acceleration took the
                  choice log loss from 1.31 to 1.18 at 0.5 s before, and from 1.47 to 1.38
                  at 1.0 s before (so it reads runs before the pass, not the pass itself:
                  frame_end is the release for 78% of passes, and the 0.5 s snapshot comes
                  after the release for 5%)
  edge features   dx, dy and distance between the two players, turned into an
                  attention bias per head
Two heads share the encoder (multi-task, which helps with little data): for each
teammate j a choice logit (softmax over the teammates = P(pass goes to j)) and a
failure logit (sigmoid = P(a pass to j fails), pass_failed: lost, or the receiver
loses it within RECEIVER_WINDOW_S). Only the pass actually played has an outcome, so
the failure head is trained on the chosen teammate.

Data: open-play passes from the whole pitch in the 18 matches without pose data,
mirrored left/right at random during training. The label is `player_targeted_id`,
the intended receiver; it is set for failed passes too, so intercepted passes count
as choices. Scoring: grouped cross-validation, N_FOLDS folds of whole matches, on the
held-out own-half passes:
  choice     log loss of the teammate actually picked, top-1 accuracy
  outcome    log loss, Brier and AUC of pass_failed on the pass played
(Against a conditional-logit choice model and a pass-outcome GAM on the same folds, in
an earlier version of this project: choice log loss 1.32 vs 1.71, outcome AUC 0.87 vs
0.86.)
Smoothness: the press credit moves one defender at a time and re-predicts, so the
model must respond smoothly. For held-out passes, each opponent within 30 m of the
ball is moved 1 m in a random direction and the change in the onward risk
sum_j w_j q_j is recorded.

Training, scoring and saving: bin/train_pass_gnn.py.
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

from tracking_gnn import gnn_common as common    # shared with ball_loss_gnn.py

OUT_OF_PLAY = ["throw_in_for", "throw_in_against", "corner_against", "goal_kick_for"]   # as in the ball-loss GAM
RECEIVER_WINDOW_S = 1.5     # a receiver losing the ball this soon counts against the pass
SNAPSHOT_LAG = 5            # frames before frame_end at which the graph is taken (see below)
USE_VELOCITY = True
SMOOTH_PASSES = 300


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
            | pl.col("game_interruption_after").is_in(OUT_OF_PLAY).fill_null(False)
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
    frames = common.read_frames(match_dir / f"{match_id}_tracking_extrapolated.jsonl",
                             {f - SNAPSHOT_LAG - k for f in passes["frame_end"] for k in (0, common.VEL_LAG, 2 * common.VEL_LAG)})
    out = []
    for r in passes.iter_rows(named=True):
        t = r["frame_end"] - SNAPSHOT_LAG
        now, before = frames.get(t), (frames.get(t - common.VEL_LAG, {}) if USE_VELOCITY else {})
        before2 = frames.get(t - 2 * common.VEL_LAG, {}) if USE_VELOCITY else {}
        if not now or r["player_id"] not in now or r["target_id"] not in now:
            continue
        s = -1.0 if r["flip"] else 1.0
        pos = {p: (s * x, s * y) for p, (x, y) in now.items()}
        prev = {p: (s * x, s * y) for p, (x, y) in before.items()}
        prev2 = {p: (s * x, s * y) for p, (x, y) in before2.items()}
        vel = {p: tuple(float(np.clip(s * (a - b) / common.VEL_WINDOW_S, -common.MAX_SPEED, common.MAX_SPEED))
                        for a, b in zip(now[p], before[p])) if p in before else (0.0, 0.0) for p in now}
        g = common.make_graph(pos, vel, team_of, keepers, r["player_id"], r["team_id"], prev, prev2)
        if r["target_id"] not in g["ids"]:
            continue
        g.update(match_id=match_id, event_id=r["event_id"], target=g["ids"].index(r["target_id"]),
                 failed=int(r["pass_failed"]), own_half=bool(r["own_half"]),
                 raw=dict(pos=pos, prev=prev, prev2=prev2, vel=vel, team_of=team_of, keepers=keepers,
                          passer=r["player_id"], team_id=r["team_id"]))
        out.append(g)
    return out


def build() -> list:
    return [g for d in sorted(common.DATA_DIR.iterdir())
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
        pair = torch.cat([d, d.norm(dim=-1, keepdim=True)], -1) # / 30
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
    """PassGNN fitted on samples[train_idx], early-stopped on samples[val_idx]."""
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


def smoothness(model, graphs, rng):
    """|change in sum_j w_j q_j| when one opponent within 30 m of the ball moves 1 m."""
    rows = []
    for g in graphs:
        raw = g["raw"]
        bx, by = raw["pos"][raw["passer"]]
        # one opponent moved in all three frames, so his velocity and acceleration are unchanged
        shift = lambda fr, d, dx, dy: {**fr, d: (fr[d][0] + dx, fr[d][1] + dy)} if d in fr else fr
        regraph = lambda d=None, dx=0.0, dy=0.0: common.make_graph(
            shift(raw["pos"], d, dx, dy), raw["vel"], raw["team_of"], raw["keepers"], raw["passer"], raw["team_id"],
            shift(raw["prev"], d, dx, dy), shift(raw["prev2"], d, dx, dy))
        (w0, q0), = predict(model, [regraph()])
        base = float(w0 @ q0)
        for d, (x, y) in raw["pos"].items():
            if raw["team_of"].get(d) == raw["team_id"] or math.hypot(x - bx, y - by) > 30:
                continue
            a = rng.uniform(0, 2 * math.pi)
            (w1, q1), = predict(model, [regraph(d, math.cos(a), math.sin(a))])
            rows.append(dict(gnn=abs(float(w1 @ q1) - base)))
    return pl.DataFrame(rows)


def cross_validate(samples, n_folds, seed=0):
    """Grouped CV over matches, `n_folds` folds of whole matches, scored on the held-out
    own-half passes; `seed` for training and the smoothness sample."""
    matches = sorted({g["match_id"] for g in samples})
    rng = np.random.default_rng(seed)
    res = {k: [] for k in ("p", "top1", "y", "q")}
    smooth = []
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
        smooth.append(smoothness(model, [test[i] for i in rng.choice(len(test), min(
            SMOOTH_PASSES // n_folds, len(test)), replace=False)], rng))
        print(f"fold {k + 1}/{n_folds}: {len(tr)} training graphs, {len(test)} test passes, "
              f"{epochs} epochs, {time.time() - t0:.0f} s", flush=True)
    scores = pl.DataFrame([_choice_scores("GNN", np.array(res["p"]), res["top1"]),
                           _outcome_scores("GNN", np.array(res["y"]), np.array(res["q"]))])
    return scores, pl.concat(smooth)
