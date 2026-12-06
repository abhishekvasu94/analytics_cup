"""Shared by the pass GNN (pass_gnn.py) and the ball-loss GNN (ball_loss_gnn.py): where
the match data is (matches_dir), reading tracking frames, building one graph per snapshot,
padding graphs into a batch, the attention layer, and the network and training settings.

The match data is SkillCorner's opendata repository (github.com/SkillCorner/opendata):
set the environment variable OPENDATA_ROOT to the path of your checkout of it.

A graph has a node for every player on the pitch (at most MAX_N), positions flipped so
the team on the ball attacks +x:
  node features   NODE_FEATURES: x, y, vx, vy (velocity over the last VEL_WINDOW_S),
                  teammate of the player on the ball, the player on the ball (`passer`),
                  goalkeeper, distance to the player on the ball
  options         the teammates of the player on the ball (opt), the possible receivers
"""
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

OPENDATA_ENV_VAR = "OPENDATA_ROOT"         # environment variable: path of the opendata checkout
POSE_MATCHES = {1925299, 1996435}          # excluded: kept for the pose analysis
# SkillCorner game_interruption_after values that count as losing the ball (both models)
OUT_OF_PLAY = ["throw_in_for", "throw_in_against", "corner_against", "goal_kick_for"]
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
NODE_FEATURES = ["x", "y", "vx", "vy", "teammate", "passer", "goalkeeper", "dist_passer"]
VEL_SCALE = 8.0
DISTANCE_SCALE_M = 30.0     # distances fed to the networks are divided by this: the edge features
                            # (each pair's dx, dy, distance) and the dist_passer node feature


# --- data -----------------------------------------------------------------------------
def matches_dir() -> Path:
    """<OPENDATA_ROOT>/data/matches: one folder per match of SkillCorner's opendata, from
    the OPENDATA_ROOT environment variable (the path of your opendata checkout)."""
    root = os.environ.get(OPENDATA_ENV_VAR)
    if not root:
        raise RuntimeError(f"Set the {OPENDATA_ENV_VAR} environment variable to the path of your checkout "
                           f"of github.com/SkillCorner/opendata, e.g. export {OPENDATA_ENV_VAR}=/path/to/opendata")
    path = Path(root).expanduser() / "data" / "matches"
    if not path.is_dir():
        raise RuntimeError(f"{path} does not exist: {OPENDATA_ENV_VAR} ({root}) should be the root of "
                           f"the opendata checkout, the folder that contains data/matches")
    return path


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
def make_graph(pos, vel, team_of, keepers, passer, team_id):
    """Arrays for one pass: pos / vel {player_id: (x, y)} attacking +x.
    Returns a dict: ids (the n players, nearest the passer first), nodes (n, NODE_FEATURES),
    xy (n, 2), opt (n,) the option mask (teammates other than the passer) and passer (the
    passer's node index)."""
    px, py = pos[passer]
    ids = sorted(pos, key=lambda p: math.hypot(pos[p][0] - px, pos[p][1] - py))[:MAX_N]
    nodes, opt = [], []
    for p in ids:
        (x, y), (vx, vy) = pos[p], vel.get(p, (0.0, 0.0))
        mate = team_of.get(p) == team_id
        nodes.append([x / LENGTH_HALF, y / WIDTH_HALF, vx / VEL_SCALE, vy / VEL_SCALE, float(mate), float(p == passer),
                      float(p in keepers), math.hypot(x - px, y - py) / DISTANCE_SCALE_M])
        opt.append(mate and p != passer)
    return dict(ids=ids, nodes=np.array(nodes, np.float32), xy=np.array([pos[p] for p in ids], np.float32),
                opt=np.array(opt), passer=ids.index(passer))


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
        for c in ("y", "vy"):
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
