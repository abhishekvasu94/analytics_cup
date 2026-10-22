"""A graph attention network for pass destination and pass outcome: for the player on
the ball, P(he passes to teammate j) and P(a pass to j fails).

One graph per pass, SNAPSHOT_LAG frames (0.5 s) before the possession ends: SkillCorner
ends a possession a few frames after the ball has gone, and at frame_end the receiver's
and the defenders' velocities already react to the pass. On two folds the choice log
loss was 1.15 at frame_end, 1.32 at 0.5 s before, 1.55 at frame_end without
velocities, so part of the gain at frame_end was the pass itself; 0.5 s before is also
the ball-loss GAM's convention. A node for every player on the pitch,
positions flipped so the passer's team attacks +x, every node attending to every
other (a complete graph, so attention plays the role of message passing).
  node features   x, y, vx, vy (velocity over the last 0.4 s), teammate of the passer,
                  passer, goalkeeper, distance to the passer
  edge features   dx, dy and distance between the two players, turned into an
                  attention bias per head
  option features for each teammate j, engineered pass features (OPTION_FEATURES,
                  see features(): distance, progress, lane, the receiver's
                  surroundings and location, pressure on the passer), so the network
                  does not have to learn the geometry from scratch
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

Outputs (outputs/pass_gnn/): pass_gnn_cv_scores.csv, pass_gnn_smoothness.csv and
pass_gnn.pt (the network fitted on every match, with its feature scaling).

    python pass_gnn.py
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

DATA_DIR = Path("/Users/abhishekvasu/Documents/workspace/opendata/data/matches")
POSE_MATCHES = {1925299, 1996435}          # excluded: kept for the pose analysis
OUT_DIR = Path(__file__).resolve().parent / "outputs" / "pass_gnn"
HALF = 105.0 / 2
FPS = 10
VEL_WINDOW_S = 0.4          # velocities: change in position over this window
OUT_OF_PLAY = ["throw_in_for", "throw_in_against", "corner_against", "goal_kick_for"]   # as in the ball-loss GAM
RECEIVER_WINDOW_S = 1.0     # a receiver losing the ball this soon counts against the pass
CAP_M = 15.0                # cap on the distance features
LANE_TRIM_M = 2.0           # lane = the pass minus this much at each end
LANE_CLOSE_M = 2.0          # an opponent this close to the lane is in it
LANE_OPEN_M = 5.0           # a lane this clear counts as fully open for forward_open
SEED = 0
MAX_N = 24                  # players per graph (normally 22)
VEL_LAG = round(VEL_WINDOW_S * FPS)
SNAPSHOT_LAG = 5            # frames before frame_end at which the graph is taken (see below)
USE_VELOCITY = True
MAX_SPEED = 12.0            # m/s, clip for tracking noise
HIDDEN, HEADS, LAYERS, DROPOUT = 64, 4, 2, 0.1
LR, WEIGHT_DECAY, BATCH = 1e-3, 1e-4, 128
MAX_EPOCHS, PATIENCE = 80, 8
N_FOLDS = 6
N_VAL_MATCHES = 2           # training matches held back for early stopping
SMOOTH_PASSES = 300
OPTION_FEATURES = ["dist_m", "forward_m", "open_m", "n_within_5", "goalkeeper", "recv_x", "recv_abs_y",
                   "forward_deep", "lane_m", "lane_n", "forward_open", "passer_open_m", "passer_n_within_5"]
NODE_FEATURES = ["x", "y", "vx", "vy", "teammate", "passer", "goalkeeper", "dist_passer"]


# --- passes ---------------------------------------------------------------------------
def load_passes(match_dir: Path, own_half_only=True) -> pl.DataFrame:
    """Open-play passes of one match (own half only, unless not `own_half_only`):
    release frame, passer, intended receiver, outcome and the attacking direction."""
    match_id = int(match_dir.name)
    ev = pl.read_csv(match_dir / f"{match_id}_dynamic_events.csv", infer_schema_length=100_000)
    pp = ev.filter(pl.col("event_type") == "player_possession").sort("frame_start")
    # Set-piece spells, as in ball_loss_tracking_gam.py: a spell starts at a change of
    # team or a restart; spells that start with a restart (or the kick-off) are dropped.
    restart = pl.col("game_interruption_before").is_not_null()
    new_spell = (pl.col("team_id") != pl.col("team_id").shift(1).over("period")).fill_null(True) | restart
    pp = (pp.with_columns(spell=new_spell.cast(pl.Int32).cum_sum().over("period"))
            .with_columns(from_set_piece=(restart | (pl.col("spell") == 1)).first().over("period", "spell")))
    # Outcome (pass_failed): the pass fails (not `successful`, or the possession is lost
    # by the ball-loss rules: the opponent has the next possession, the ball goes out of
    # play, possession_loss), or the team keeps it but the next possession is lost within
    # RECEIVER_WINDOW_S of its start (the receiver loses it straight away).
    nxt = lambda c: pl.col(c).shift(-1).over("period")
    lost = ((pl.col("team_id").shift(-1).over("period") != pl.col("team_id"))
            | pl.col("game_interruption_after").is_in(OUT_OF_PLAY).fill_null(False)
            | (pl.col("end_type") == "possession_loss"))
    pp = pp.with_columns(lost=lost, has_next=pl.col("team_id").shift(-1).over("period").is_not_null())
    quick_loss = (nxt("lost") & ((nxt("frame_end") - nxt("frame_start")) <= RECEIVER_WINDOW_S * FPS)).fill_null(False)
    pp = pp.with_columns(pass_failed=((pl.col("pass_outcome") != "successful").fill_null(True) | pl.col("lost")
                                      | ((nxt("team_id") == pl.col("team_id")) & quick_loss)).cast(pl.Int8))
    return (pp.filter(pl.col("end_type") == "pass", pl.col("player_targeted_id").is_not_null(),
                      (pl.col("x_end") <= 0) | (not own_half_only), ~pl.col("from_set_piece"), pl.col("has_next"))
            .select(pl.lit(match_id).alias("match_id"), "event_id", "frame_end", "player_id", "team_id",
                    pl.col("player_targeted_id").cast(pl.Int64).alias("target_id"), "pass_outcome",
                    "pass_failed", own_half=pl.col("x_end") <= 0,
                    flip=pl.col("attacking_side") == "right_to_left"))


def read_frames(path, wanted: set) -> dict:
    """{frame: {player_id: (x, y)}} for the wanted frames only."""
    out = {}
    with open(path) as fh:
        for line in fh:
            frame = int(line[10:line.index(",", 10)])        # line starts '{"frame": N,'
            if frame in wanted:
                out[frame] = {p["player_id"]: (p["x"], p["y"])
                              for p in json.loads(line)["player_data"]}
    return out


# --- pass features --------------------------------------------------------------------
def _segment_distance(p, a, b):
    """Distance from point p to the segment a -> b."""
    (px, py), (ax, ay), (bx, by) = p, a, b
    dx, dy = bx - ax, by - ay
    t = 0.0 if dx == dy == 0 else min(1.0, max(0.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - ax - t * dx, py - ay - t * dy)


def _lane(passer, mate):
    """The middle of the pass passer -> mate, LANE_TRIM_M clear of each end (just
    the midpoint for a pass too short to trim)."""
    d = math.hypot(mate[0] - passer[0], mate[1] - passer[1])
    if d <= 2 * LANE_TRIM_M:
        mid = ((passer[0] + mate[0]) / 2, (passer[1] + mate[1]) / 2)
        return mid, mid
    k = LANE_TRIM_M / d
    return ((passer[0] + k * (mate[0] - passer[0]), passer[1] + k * (mate[1] - passer[1])),
            (mate[0] - k * (mate[0] - passer[0]), mate[1] - k * (mate[1] - passer[1])))


def features(passer, mate, opponents, is_keeper):
    """The OPTION_FEATURES of a pass from `passer` to the teammate at `mate` ((x, y), the
    team attacking +x), with the opponents at `opponents` [(x, y), ...]:
      dist_m, forward_m   pass distance; j's x minus the passer's x
      open_m, n_within_5  distance from j to his nearest opponent (capped at CAP_M);
                          opponents within 5 m of j (capped at 3)
      goalkeeper          1 if j is the goalkeeper
      recv_x, recv_abs_y  j's distance from his own goal line; |y|
      forward_deep        forward_m x how deep the passer is (1 at his goal line, 0 at halfway)
      lane_m, lane_n      closest opponent to the middle of the pass (LANE_TRIM_M clear of
                          each end; capped at CAP_M); opponents within LANE_CLOSE_M of it
      forward_open        max(forward_m, 0) * min(lane_m, LANE_OPEN_M) / LANE_OPEN_M
      passer_open_m, passer_n_within_5   the same pressure measures on the passer"""
    opp = [math.hypot(ox - mate[0], oy - mate[1]) for ox, oy in opponents]
    on_passer = [math.hypot(ox - passer[0], oy - passer[1]) for ox, oy in opponents]
    a, b = _lane(passer, mate)
    lane = [_segment_distance(o, a, b) for o in opponents]
    lane_m = min(min(lane, default=CAP_M), CAP_M)
    forward = mate[0] - passer[0]
    return dict(dist_m=math.hypot(mate[0] - passer[0], mate[1] - passer[1]),
                forward_m=forward,
                open_m=min(min(opp, default=CAP_M), CAP_M),
                n_within_5=min(sum(d <= 5.0 for d in opp), 3),
                goalkeeper=int(is_keeper),
                recv_x=mate[0] + HALF,
                recv_abs_y=abs(mate[1]),
                forward_deep=forward * min(max(-passer[0] / HALF, 0.0), 1.0),
                lane_m=lane_m,
                lane_n=sum(d <= LANE_CLOSE_M for d in lane),
                forward_open=max(forward, 0.0) * min(lane_m, LANE_OPEN_M) / LANE_OPEN_M,
                passer_open_m=min(min(on_passer, default=CAP_M), CAP_M),
                passer_n_within_5=min(sum(d <= 5.0 for d in on_passer), 3))


# --- graphs ---------------------------------------------------------------------------
def make_graph(pos, vel, team_of, keepers, passer, team_id):
    """Arrays for one pass: pos / vel {player_id: (x, y)} attacking +x. Returns ids,
    nodes (n, NODE_FEATURES), xy (n, 2), option mask (n,) and option features (n,
    OPTION_FEATURES); teammates other than the passer are the options."""
    px, py = pos[passer]
    ids = sorted(pos, key=lambda p: math.hypot(pos[p][0] - px, pos[p][1] - py))[:MAX_N]
    opp_xy = [pos[p] for p in ids if team_of.get(p) != team_id]
    nodes, opt, feats = [], [], []
    for p in ids:
        (x, y), (vx, vy) = pos[p], vel.get(p, (0.0, 0.0))
        mate = team_of.get(p) == team_id
        nodes.append([x / HALF, y / 34.0, vx / 8.0, vy / 8.0, float(mate), float(p == passer),
                      float(p in keepers), math.hypot(x - px, y - py) / 30.0])
        is_opt = mate and p != passer
        opt.append(is_opt)
        f_ = features(pos[passer], pos[p], opp_xy, p in keepers) if is_opt else {}
        feats.append([float(f_.get(c, 0.0)) for c in OPTION_FEATURES])
    return dict(ids=ids, nodes=np.array(nodes, np.float32), xy=np.array([pos[p] for p in ids], np.float32),
                opt=np.array(opt), feats=np.array(feats, np.float32), passer=ids.index(passer))


def load_match(match_dir: Path) -> list:
    """One sample per open-play pass of the match (whole pitch)."""
    match_id = int(match_dir.name)
    meta = json.loads((match_dir / f"{match_id}_match.json").read_text())
    team_of = {p["id"]: p["team_id"] for p in meta["players"]}
    keepers = {p["id"] for p in meta["players"] if p["player_role"]["acronym"] == "GK"}
    passes = load_passes(match_dir, own_half_only=False)
    frames = read_frames(match_dir / f"{match_id}_tracking_extrapolated.jsonl",
                             {f - SNAPSHOT_LAG - k for f in passes["frame_end"] for k in (0, VEL_LAG)})
    out = []
    for r in passes.iter_rows(named=True):
        t = r["frame_end"] - SNAPSHOT_LAG
        now, before = frames.get(t), (frames.get(t - VEL_LAG, {}) if USE_VELOCITY else {})
        if not now or r["player_id"] not in now or r["target_id"] not in now:
            continue
        s = -1.0 if r["flip"] else 1.0
        pos = {p: (s * x, s * y) for p, (x, y) in now.items()}
        vel = {p: tuple(float(np.clip(s * (a - b) / VEL_WINDOW_S, -MAX_SPEED, MAX_SPEED))
                        for a, b in zip(now[p], before[p])) if p in before else (0.0, 0.0) for p in now}
        g = make_graph(pos, vel, team_of, keepers, r["player_id"], r["team_id"])
        if r["target_id"] not in g["ids"]:
            continue
        g.update(match_id=match_id, event_id=r["event_id"], target=g["ids"].index(r["target_id"]),
                 failed=int(r["pass_failed"]), own_half=bool(r["own_half"]),
                 raw=dict(pos=pos, vel=vel, team_of=team_of, keepers=keepers,
                          passer=r["player_id"], team_id=r["team_id"]))
        out.append(g)
    return out


def build() -> list:
    return [g for d in sorted(DATA_DIR.iterdir())
            if d.is_dir() and int(d.name) not in POSE_MATCHES for g in load_match(d)]


def collate(samples, mirror=False):
    """Pad a list of graphs to MAX_N nodes; `mirror` flips y at random per sample."""
    b = len(samples)
    nodes = np.zeros((b, MAX_N, len(NODE_FEATURES)), np.float32)
    xy = np.zeros((b, MAX_N, 2), np.float32)
    feats = np.zeros((b, MAX_N, len(OPTION_FEATURES)), np.float32)
    node_mask, opt = np.zeros((b, MAX_N), bool), np.zeros((b, MAX_N), bool)
    for i, g in enumerate(samples):
        n = len(g["ids"])
        nodes[i, :n], xy[i, :n], feats[i, :n] = g["nodes"], g["xy"], g["feats"]
        node_mask[i, :n], opt[i, :n] = True, g["opt"]
    if mirror:
        flip = np.random.rand(b) < 0.5
        nodes[flip, :, 1] *= -1        # y
        nodes[flip, :, 3] *= -1        # vy
        xy[flip, :, 1] *= -1           # option features are left/right symmetric
    t = lambda a: torch.from_numpy(a)
    return dict(nodes=t(nodes), xy=t(xy), feats=t(feats), node_mask=t(node_mask), opt=t(opt),
                passer=torch.tensor([g["passer"] for g in samples]),
                target=torch.tensor([g.get("target", 0) for g in samples]),
                failed=torch.tensor([float(g.get("failed", 0)) for g in samples]))


# --- network --------------------------------------------------------------------------
class AttentionLayer(nn.Module):
    """Pre-norm multi-head attention over all players with a learned pairwise bias,
    then a feed-forward block; both residual."""

    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(HIDDEN), nn.LayerNorm(HIDDEN)
        self.qkv, self.out = nn.Linear(HIDDEN, 3 * HIDDEN), nn.Linear(HIDDEN, HIDDEN)
        self.ffn = nn.Sequential(nn.Linear(HIDDEN, 2 * HIDDEN), nn.GELU(), nn.Linear(2 * HIDDEN, HIDDEN))
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, h, bias, key_mask):
        b, n, _ = h.shape
        q, k, v = self.qkv(self.ln1(h)).view(b, n, 3, HEADS, HIDDEN // HEADS).permute(2, 0, 3, 1, 4)
        att = q @ k.transpose(-1, -2) / math.sqrt(HIDDEN // HEADS) + bias
        att = att.masked_fill(~key_mask[:, None, None, :], float("-inf")).softmax(-1)
        h = h + self.drop(self.out((self.drop(att) @ v).transpose(1, 2).reshape(b, n, HIDDEN)))
        return h + self.drop(self.ffn(self.ln2(h)))


class PassGNN(nn.Module):
    def __init__(self, feat_mu, feat_sd):
        super().__init__()
        self.register_buffer("feat_mu", torch.as_tensor(feat_mu, dtype=torch.float32))
        self.register_buffer("feat_sd", torch.as_tensor(feat_sd, dtype=torch.float32))
        self.embed = nn.Sequential(nn.Linear(len(NODE_FEATURES), HIDDEN), nn.GELU(), nn.Linear(HIDDEN, HIDDEN))
        self.edge = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, HEADS * LAYERS))
        self.layers = nn.ModuleList(AttentionLayer() for _ in range(LAYERS))
        self.head = nn.Sequential(nn.Linear(2 * HIDDEN + len(OPTION_FEATURES), HIDDEN), nn.GELU(),
                                  nn.Dropout(DROPOUT), nn.Linear(HIDDEN, 2))

    def forward(self, batch):
        """(choice logits, failure logits), each (batch, MAX_N); choice logits are -inf
        for everyone who is not an option."""
        xy, node_mask = batch["xy"], batch["node_mask"]
        d = xy[:, :, None, :] - xy[:, None, :, :]
        pair = torch.cat([d / 30.0, d.norm(dim=-1, keepdim=True) / 30.0], -1)
        bias = self.edge(pair).permute(0, 3, 1, 2)                       # (b, heads*layers, n, n)
        h = self.embed(batch["nodes"])
        for i, layer in enumerate(self.layers):
            h = layer(h, bias[:, i * HEADS:(i + 1) * HEADS], node_mask)
        passer = h[torch.arange(len(h)), batch["passer"]][:, None, :].expand_as(h)
        feats = (batch["feats"] - self.feat_mu) / self.feat_sd
        out = self.head(torch.cat([h, passer, feats], -1))
        return out[..., 0].masked_fill(~batch["opt"], float("-inf")), out[..., 1]


def _loss(model, batch):
    choice, fail = model(batch)
    idx = torch.arange(len(choice))
    return (F.cross_entropy(choice, batch["target"])
            + F.binary_cross_entropy_with_logits(fail[idx, batch["target"]], batch["failed"]))


def train(samples, train_idx, val_idx, seed=SEED):
    """PassGNN fitted on samples[train_idx], early-stopped on samples[val_idx]."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr = [samples[i] for i in train_idx]
    feats = np.concatenate([g["feats"][g["opt"]] for g in tr])
    model = PassGNN(feats.mean(0), feats.std(0) + 1e-6)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    val = collate([samples[i] for i in val_idx])
    best, best_state, waited = float("inf"), None, 0
    for epoch in range(MAX_EPOCHS):
        model.train()
        np.random.shuffle(tr)
        for k in range(0, len(tr), BATCH):
            opt.zero_grad()
            _loss(model, collate(tr[k:k + BATCH], mirror=True)).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = _loss(model, val).item()
        if v < best - 1e-4:
            best, best_state, waited = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            waited += 1
            if waited >= PATIENCE:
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
        choice, fail = model(collate(chunk))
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
        regraph = lambda pos: make_graph(pos, raw["vel"], raw["team_of"], raw["keepers"], raw["passer"], raw["team_id"])
        (w0, q0), = predict(model, [regraph(raw["pos"])])
        base = float(w0 @ q0)
        for d, (x, y) in raw["pos"].items():
            if raw["team_of"].get(d) == raw["team_id"] or math.hypot(x - bx, y - by) > 30:
                continue
            a = rng.uniform(0, 2 * math.pi)
            (w1, q1), = predict(model, [regraph({**raw["pos"], d: (x + math.cos(a), y + math.sin(a))})])
            rows.append(dict(gnn=abs(float(w1 @ q1) - base)))
    return pl.DataFrame(rows)


def cross_validate(samples, max_folds=N_FOLDS):
    """Grouped CV over matches (the first `max_folds` of N_FOLDS), scored on the held-out
    own-half passes."""
    matches = sorted({g["match_id"] for g in samples})
    rng = np.random.default_rng(SEED)
    res = {k: [] for k in ("p", "top1", "y", "q")}
    smooth = []
    for k in range(max_folds):
        test_m = set(matches[k::N_FOLDS])
        train_m = [m for m in matches if m not in test_m]
        val_m = set(train_m[:N_VAL_MATCHES])
        tr = [i for i, g in enumerate(samples) if g["match_id"] not in test_m | val_m]
        va = [i for i, g in enumerate(samples) if g["match_id"] in val_m]
        t0 = time.time()
        model, epochs = train(samples, tr, va)
        test = [g for g in samples if g["match_id"] in test_m and g["own_half"]]
        for g, (w, q) in zip(test, predict(model, test)):
            ti = list(np.flatnonzero(g["opt"])).index(g["target"])
            res["p"].append(w[ti]); res["top1"].append(int(np.argmax(w) == ti))
            res["y"].append(g["failed"]); res["q"].append(q[ti])
        smooth.append(smoothness(model, [test[i] for i in rng.choice(len(test), min(
            SMOOTH_PASSES // N_FOLDS, len(test)), replace=False)], rng))
        print(f"fold {k + 1}/{N_FOLDS}: {len(tr)} training graphs, {len(test)} test passes, "
              f"{epochs} epochs, {time.time() - t0:.0f} s", flush=True)
    scores = pl.DataFrame([_choice_scores("GNN", np.array(res["p"]), res["top1"]),
                           _outcome_scores("GNN", np.array(res["y"]), np.array(res["q"]))])
    return scores, pl.concat(smooth)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    t0 = time.time()
    samples = build()
    own = sum(g["own_half"] for g in samples)
    print(f"{len(samples)} open-play passes ({own} in the own half), "
          f"{len({g['match_id'] for g in samples})} matches, {time.time() - t0:.0f} s")
    scores, smooth = cross_validate(samples)
    print(f"grouped CV ({N_FOLDS} folds of whole matches), scored on own-half passes:")
    print(scores)
    scores.write_csv(OUT_DIR / "pass_gnn_cv_scores.csv")
    print("change in onward risk sum(w q) when one opponent moves 1 m:")
    print(smooth.select(pl.len().alias("moves"), *[pl.col("gnn").quantile(q).alias(f"p{int(100 * q)}")
                                                    for q in (0.5, 0.95, 0.99)]))
    smooth.write_csv(OUT_DIR / "pass_gnn_smoothness.csv")

    matches = sorted({g["match_id"] for g in samples})
    val_m = set(matches[:N_VAL_MATCHES])
    model, epochs = train(samples, [i for i, g in enumerate(samples) if g["match_id"] not in val_m],
                          [i for i, g in enumerate(samples) if g["match_id"] in val_m])
    torch.save(dict(state=model.state_dict(), option_features=OPTION_FEATURES, node_features=NODE_FEATURES),
               OUT_DIR / "pass_gnn.pt")
    print(f"final model: {epochs} epochs; wrote pass_gnn_cv_scores.csv pass_gnn_smoothness.csv pass_gnn.pt to",
          OUT_DIR)


if __name__ == "__main__":
    main()
