"""Shared by the pass GNN (pass_gnn.py) and the ball-loss GNN (ball_loss_gnn.py): the
data paths, reading tracking frames, building one graph per snapshot, padding graphs
into a batch, the attention layer, and the network and training settings.

A graph has a node for every player on the pitch (at most MAX_N), positions flipped so
the team on the ball attacks +x:
  node features   NODE_FEATURES: x, y, vx, vy (velocity over the last VEL_WINDOW_S),
                  teammate of the player on the ball, the player on the ball (`passer`),
                  goalkeeper, distance to the player on the ball; with USE_ACCELERATION
                  also ax, ay (acceleration: the change in velocity over the last
                  VEL_WINDOW_S, accelerations())
  options         the teammates of the player on the ball (opt), the possible receivers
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
MAX_N = 22                  # players per graph (normally 22)
HIDDEN, HEADS, LAYERS, DROPOUT = 64, 4, 2, 0.1
LR, WEIGHT_DECAY, BATCH = 1e-3, 1e-4, 128
MAX_EPOCHS, PATIENCE = 80, 8
N_VAL_MATCHES = 2           # training matches held back for early stopping
USE_ACCELERATION = False    # True: the nodes also get ax, ay (retrain both models after changing it)
NODE_FEATURES = (["x", "y", "vx", "vy", "teammate", "passer", "goalkeeper", "dist_passer"]
                 + (["ax", "ay"] if USE_ACCELERATION else []))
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


# --- graphs ---------------------------------------------------------------------------
def make_graph(pos, vel, team_of, keepers, passer, team_id, prev=None, prev2=None):
    """Arrays for one pass: pos / vel {player_id: (x, y)} attacking +x; prev / prev2: the
    positions VEL_LAG and 2 VEL_LAG frames earlier, for the accelerations (0 without them;
    not used unless USE_ACCELERATION).
    Returns ids, nodes (n, NODE_FEATURES), xy (n, 2) and the option mask (n,): teammates
    other than the passer are the options."""
    px, py = pos[passer]
    ids = sorted(pos, key=lambda p: math.hypot(pos[p][0] - px, pos[p][1] - py))[:MAX_N]
    nodes, opt = [], []
    for p in ids:
        (x, y), (vx, vy) = pos[p], vel.get(p, (0.0, 0.0))
        mate = team_of.get(p) == team_id
        nodes.append([x / LENGTH_HALF, y / WIDTH_HALF, vx / VEL_SCALE, vy / VEL_SCALE, float(mate), float(p == passer),
                      float(p in keepers), math.hypot(x - px, y - py)]) # / 30
        opt.append(mate and p != passer)
    nodes = np.array(nodes, np.float32)
    if USE_ACCELERATION:
        nodes = np.concatenate([nodes, accelerations(ids, pos, prev, prev2)], 1)
    return dict(ids=ids, nodes=nodes, xy=np.array([pos[p] for p in ids], np.float32),
                opt=np.array(opt), passer=ids.index(passer))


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
    nodes = np.zeros((b, MAX_N, len(NODE_FEATURES)), np.float32)
    xy = np.zeros((b, MAX_N, 2), np.float32)
    node_mask, opt = np.zeros((b, MAX_N), bool), np.zeros((b, MAX_N), bool)
    for i, g in enumerate(samples):
        n = len(g["ids"])
        nodes[i, :n], xy[i, :n] = g["nodes"], g["xy"]
        node_mask[i, :n], opt[i, :n] = True, g["opt"]
    if mirror:
        flip = np.random.rand(b) < 0.5
        for c in ("y", "vy", "ay"):
            if c in NODE_FEATURES:
                nodes[flip, :, NODE_FEATURES.index(c)] *= -1
        xy[flip, :, 1] *= -1
    t = lambda a: torch.from_numpy(a)
    return dict(nodes=t(nodes), xy=t(xy), node_mask=t(node_mask), opt=t(opt),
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
