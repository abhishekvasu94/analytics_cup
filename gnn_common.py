"""Shared by the pass GNN (pass_gnn.py) and the ball-loss GNN (ball_loss_gnn.py): the
data paths, reading tracking frames, the pass-option features, building one graph per
snapshot, padding graphs into a batch, the attention layer, and the network and
training settings.

A graph has a node for every player on the pitch (at most MAX_N), positions flipped so
the team on the ball attacks +x:
  node features   NODE_FEATURES: x, y, vx, vy (velocity over the last VEL_WINDOW_S),
                  teammate of the player on the ball, the player on the ball (`passer`),
                  goalkeeper, distance to the player on the ball, ax, ay (acceleration:
                  the change in velocity over the last VEL_WINDOW_S, accelerations())
  option features OPTION_FEATURES for each teammate j of the player on the ball:
                  engineered features of a pass to j (features()); none when
                  USE_OPTION_FEATURES is False
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

DATA_DIR = Path("/Users/abhishekvasu/Documents/workspace/opendata/data/matches")
POSE_MATCHES = {1925299, 1996435}          # excluded: kept for the pose analysis
LENGTH_HALF = 52.5
WIDTH_HALF = 34.0
FPS = 10
VEL_WINDOW_S = 0.4          # velocities: change in position over this window
VEL_LAG = round(VEL_WINDOW_S * FPS)
MAX_SPEED = 12.0            # m/s, clip for tracking noise
CAP_M = 15.0                # cap on the distance features
LANE_TRIM_M = 2.0           # lane = the pass minus this much at each end
LANE_CLOSE_M = 2.0          # an opponent this close to the lane is in it
LANE_OPEN_M = 5.0           # a lane this clear counts as fully open for forward_open
MAX_N = 22                  # players per graph (normally 22)
HIDDEN, HEADS, LAYERS, DROPOUT = 64, 4, 2, 0.1
LR, WEIGHT_DECAY, BATCH = 1e-3, 1e-4, 128
MAX_EPOCHS, PATIENCE = 80, 8
N_VAL_MATCHES = 2           # training matches held back for early stopping
USE_OPTION_FEATURES = False # False: the networks get no engineered pass features (nodes and edges only)
ALL_OPTION_FEATURES = ["dist_m", "forward_m", "open_m", "n_within_5", "goalkeeper", "recv_x", "recv_abs_y",
                       "forward_deep", "lane_m", "lane_n", "forward_open", "passer_open_m", "passer_n_within_5"]
OPTION_FEATURES = ALL_OPTION_FEATURES if USE_OPTION_FEATURES else []
CKPT_TAG = "" if USE_OPTION_FEATURES else "_nofeat"    # added to the checkpoint and score file names
NODE_FEATURES = ["x", "y", "vx", "vy", "teammate", "passer", "goalkeeper", "dist_passer", "ax", "ay"]
MAX_ACC = 10.0              # m/s^2, clip for tracking noise
ACC_SCALE = 5.0             # ax, ay are divided by this in the nodes
VEL_SCALE = 8.0


# --- tracking -------------------------------------------------------------------------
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
                recv_x=mate[0] + LENGTH_HALF,
                recv_abs_y=abs(mate[1]),
                forward_deep=forward * min(max(-passer[0] / LENGTH_HALF, 0.0), 1.0),
                lane_m=lane_m,
                lane_n=sum(d <= LANE_CLOSE_M for d in lane),
                forward_open=max(forward, 0.0) * min(lane_m, LANE_OPEN_M) / LANE_OPEN_M,
                passer_open_m=min(min(on_passer, default=CAP_M), CAP_M),
                passer_n_within_5=min(sum(d <= 5.0 for d in on_passer), 3))


# --- graphs ---------------------------------------------------------------------------
def make_graph(pos, vel, team_of, keepers, passer, team_id, prev=None, prev2=None):
    """Arrays for one pass: pos / vel {player_id: (x, y)} attacking +x; prev / prev2: the
    positions VEL_LAG and 2 VEL_LAG frames earlier, for the accelerations (0 without them).
    Returns ids, nodes (n, NODE_FEATURES), xy (n, 2), option mask (n,) and option features
    (n, OPTION_FEATURES); teammates other than the passer are the options."""
    px, py = pos[passer]
    ids = sorted(pos, key=lambda p: math.hypot(pos[p][0] - px, pos[p][1] - py))[:MAX_N]
    opp_xy = [pos[p] for p in ids if team_of.get(p) != team_id]
    nodes, opt, feats = [], [], []
    for p in ids:
        (x, y), (vx, vy) = pos[p], vel.get(p, (0.0, 0.0))
        mate = team_of.get(p) == team_id
        nodes.append([x / LENGTH_HALF, y / WIDTH_HALF, vx / VEL_SCALE, vy / VEL_SCALE, float(mate), float(p == passer),
                      float(p in keepers), math.hypot(x - px, y - py)]) # / 30
        is_opt = mate and p != passer
        opt.append(is_opt)
        f_ = features(pos[passer], pos[p], opp_xy, p in keepers) if is_opt else {}
        feats.append([float(f_.get(c, 0.0)) for c in OPTION_FEATURES])
    nodes = np.concatenate([np.array(nodes, np.float32), accelerations(ids, pos, prev, prev2)], 1)
    return dict(ids=ids, nodes=nodes, xy=np.array([pos[p] for p in ids], np.float32),
                opt=np.array(opt), feats=np.array(feats, np.float32), passer=ids.index(passer))


def accelerations(ids, pos, prev, prev2):
    """(len(ids), 2) array of each player's (ax, ay) / ACC_SCALE: the change in velocity
    over the last VEL_WINDOW_S, from positions now (pos), VEL_LAG frames earlier (prev) and
    2 VEL_LAG frames earlier (prev2), {player_id: (x, y)}; clipped to +-MAX_ACC; 0 for a
    player missing from an earlier frame."""
    out = np.zeros((len(ids), 2), np.float32)
    for i, p in enumerate(ids):
        if prev and prev2 and p in prev and p in prev2:
            out[i] = [np.clip((a - 2 * b + c) / VEL_WINDOW_S ** 2, -MAX_ACC, MAX_ACC) / ACC_SCALE
                      for a, b, c in zip(pos[p], prev[p], prev2[p])]
    return out


def collate(samples, mirror=False):
    """Pad a list of graphs to MAX_N nodes; `mirror` flips y at random per sample."""
    b = len(samples)
    width = samples[0]["nodes"].shape[1]               # all NODE_FEATURES, or the first 8 for a checkpoint from before acceleration
    names = NODE_FEATURES[:width]
    nodes = np.zeros((b, MAX_N, width), np.float32)
    xy = np.zeros((b, MAX_N, 2), np.float32)
    feats = np.zeros((b, MAX_N, samples[0]["feats"].shape[1]), np.float32)    # as many option features as the graphs carry
    node_mask, opt = np.zeros((b, MAX_N), bool), np.zeros((b, MAX_N), bool)
    for i, g in enumerate(samples):
        n = len(g["ids"])
        nodes[i, :n], xy[i, :n], feats[i, :n] = g["nodes"], g["xy"], g["feats"]
        node_mask[i, :n], opt[i, :n] = True, g["opt"]
    if mirror:
        flip = np.random.rand(b) < 0.5
        for c in ("y", "vy", "ay"):
            if c in names:
                nodes[flip, :, names.index(c)] *= -1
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
