"""Shared by the pass GNN (pass_gnn.py) and the ball-loss GNN (ball_loss_gnn.py): reading
the match data (match_ids, read_match_json, read_match_csv, read_match_tracking_table,
read_frames), building one graph per snapshot, padding graphs into a batch, the attention
layer, and the network and training settings.

If the environment variable OPENDATA_ROOT is set to the path of a checkout of it, the files are
read from there; otherwise they are streamed from GitHub (the URLs resolved with kloppy).

A graph has a node for every player on the pitch (at most MAX_N), positions flipped so
the team on the ball attacks +x:
  node features   NODE_FEATURES: x, y, vx, vy (velocity over the last VEL_WINDOW_S),
                  teammate of the player on the ball, the player on the ball (`passer`),
                  goalkeeper, distance to the player on the ball
  options         the teammates of the player on the ball (opt), the possible receivers
"""
import io
import json
import math
import os
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import polars as pl
import torch
from kloppy.utils import github_resolve_raw_data_url
from torch import nn
from tqdm.auto import tqdm

OPENDATA_ENV_VAR = "OPENDATA_ROOT"         # environment variable: path of an opendata checkout (optional)
OPENDATA_REPOSITORY, OPENDATA_BRANCH = "SkillCorner/opendata", "master"
_streaming_hint_shown = False              # the "set OPENDATA_ROOT" hint is printed once per session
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
def open_opendata_file(name: str, chunk_bytes=1_000_000):
    """A binary file object for `name`, a file in the opendata repository's data folder (e.g.
    "matches.json"): the local file under OPENDATA_ROOT if that environment variable is set,
    else the file downloaded from GitHub into memory, with a progress bar (read chunk_bytes
    at a time). Use it in a `with` block."""
    root = os.environ.get(OPENDATA_ENV_VAR)
    if root:
        path = Path(root).expanduser() / "data" / name
        if not path.exists():
            raise RuntimeError(f"{path} does not exist: {OPENDATA_ENV_VAR} ({root}) should be the root of "
                               f"a checkout of github.com/{OPENDATA_REPOSITORY} (the folder that contains data/), "
                               f"or unset it to stream the data from GitHub")
        return open(path, "rb")
    global _streaming_hint_shown
    if not _streaming_hint_shown:
        print(f"Streaming the match data from github.com/{OPENDATA_REPOSITORY}. For faster access, set the "
              f"{OPENDATA_ENV_VAR} environment variable to a local checkout of it.", flush=True)
        _streaming_hint_shown = True

    url = github_resolve_raw_data_url(OPENDATA_REPOSITORY, OPENDATA_BRANCH, f"data/{name}")
    contents = io.BytesIO()
    with urlopen(url) as response:
        total_bytes = int(response.headers.get("Content-Length") or 0) or None
        with tqdm(total=total_bytes, unit="B", unit_scale=True, desc=Path(name).name, leave=False) as bar:
            while True:
                chunk = response.read(chunk_bytes)
                if not chunk:
                    break
                contents.write(chunk)
                bar.update(len(chunk))
    contents.seek(0)

    # Large files are stored with Git LFS: if their address could not be resolved, GitHub
    # serves a small pointer file in their place
    lfs_pointer_start = b"version https://git-lfs"
    if contents.getvalue()[:len(lfs_pointer_start)] == lfs_pointer_start:
        raise RuntimeError(f"GitHub served a Git LFS pointer instead of {name} ({url}); try again later, or set "
                           f"{OPENDATA_ENV_VAR} to a local checkout of github.com/{OPENDATA_REPOSITORY}")
    return contents


def open_match_file(match_id, kind: str):
    """A binary file object for one of a match's files (see open_opendata_file). kind:
    "match.json", "tracking_extrapolated.jsonl", "dynamic_events.csv" or "phases_of_play.csv"."""
    return open_opendata_file(f"matches/{match_id}/{match_id}_{kind}")


def match_ids() -> list:
    """The ids of every match in the opendata repository (its matches.json), sorted."""
    with open_opendata_file("matches.json") as file:
        matches = json.load(file)
    return sorted(match["id"] for match in matches)


def read_match_json(match_id) -> dict:
    """The match's match.json: teams, players, pitch size and periods."""
    with open_match_file(match_id, "match.json") as file:
        return json.load(file)


def read_match_csv(match_id, kind: str, **read_csv_arguments) -> pl.DataFrame:
    """One of the match's CSV files ("dynamic_events.csv" or "phases_of_play.csv") as a
    table; read_csv_arguments go to polars.read_csv."""
    with open_match_file(match_id, kind) as file:
        return pl.read_csv(file.read(), **read_csv_arguments)


def read_match_tracking_table(match_id) -> pl.DataFrame:
    """The match's whole tracking file, one row per frame."""
    with open_match_file(match_id, "tracking_extrapolated.jsonl") as file:
        return pl.read_ndjson(io.BytesIO(file.read()))


# --- tracking -------------------------------------------------------------------------
def read_frames(match_id, wanted: set) -> dict:
    """{frame: {player_id: (x, y)}} for the wanted frames only of the match's tracking,
    read a line at a time."""
    out = {}
    with open_match_file(match_id, "tracking_extrapolated.jsonl") as file:
        for line in file:
            frame = int(line[10:line.index(b",", 10)])       # line starts '{"frame": N,'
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
    """Pad a list of graphs to MAX_N nodes; `mirror` introduces a data augmentation by flippiningg y at random per sample."""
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
