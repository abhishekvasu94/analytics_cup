"""DRAFT: a graph attention network for how every player moves while a pass travels,
against press_reaction's gradient boosting (which predicts each player on his own).

Data: press_reaction.real_passes (completed own-half ground passes against a pressing
unit), one graph per pass at the snapshot (0.5 s before the possession ends); target:
each player's displacement from there to the reception (flight time T).
  nodes     every player: x, y, vx, vy, the displacement at constant velocity (v T),
            defender, receiver, passer, goalkeeper, in the pressing unit, dx / dy /
            distance to the receiver and to the passer, T
  edges     complete graph; dx, dy and distance between the two players turned into an
            attention bias per head (as in pass_gnn)
  encoder   pass_gnn.AttentionLayer x LAYERS
  head      per player (dx, dy), trained with squared error on the players tracked at
            the reception; mirrored left/right at random during training
Scoring: the press_reaction folds (N_FOLDS folds of whole matches; early stopping on
N_VAL_MATCHES of the training matches), position error at the reception for defenders
within 30 m of the receiver, the pressing unit, attackers (not the passer or receiver),
the receiver and the passer; next to frozen, constant velocity and the gradient
boosting, with match-bootstrapped intervals for GNN minus gradient boosting.
Coordination: the spread of the defenders (mean distance to their nearest teammate) and
the unit's hull area at the reception, actual against predicted.

Outputs (outputs/press_reaction/): reaction_gnn_errors.csv.

    python reaction_gnn.py
"""
import math
import time

import numpy as np
import polars as pl
import torch
from torch import nn

import pass_gnn as pg
import press_beat as pb
import press_reaction as pr

NODE_FEATURES = ["x", "y", "vx", "vy", "cv_dx", "cv_dy", "defender", "receiver", "passer", "goalkeeper", "in_unit",
                 "dx_recv", "dy_recv", "dist_recv", "dx_passer", "dy_passer", "dist_passer", "T"]
_MIRROR = [NODE_FEATURES.index(c) for c in ("y", "vy", "cv_dy", "dy_recv", "dy_passer")]
LAYERS = 3
TARGET_SCALE = 5.0          # displacements (m) are divided by this for training
LR, WEIGHT_DECAY, BATCH = 1e-3, 1e-4, 64
MAX_EPOCHS, PATIENCE = 150, 12
N_VAL_MATCHES = 2
SEED = 0


def make_graph(sc):
    """Arrays for one pass scenario (press_reaction's dict): ids, nodes, xy, target
    displacement and its mask (players tracked at the reception, if `after` is given)."""
    pos, vel, c, j, T = sc["pos"], sc["vel"], sc["passer"], sc["receiver"], sc["T"]
    (xc, yc), (xj, yj) = pos[c], pos[j]
    ids = sorted((p for p in pos if p in sc["team_of"]), key=lambda p: math.hypot(pos[p][0] - xj, pos[p][1] - yj))[:pg.MAX_N]
    nodes, target, mask = [], [], []
    after = sc.get("after", {})
    for p in ids:
        (x, y), (vx, vy) = pos[p], vel[p]
        nodes.append([x / pg.HALF, y / 34.0, vx / 8.0, vy / 8.0, vx * T / 10.0, vy * T / 10.0,
                      float(sc["team_of"][p] != sc["team"]), float(p == j), float(p == c), float(p in sc["keepers"]),
                      float(p in sc["unit"]), (xj - x) / 30.0, (yj - y) / 30.0, math.hypot(xj - x, yj - y) / 30.0,
                      (xc - x) / 30.0, (yc - y) / 30.0, math.hypot(xc - x, yc - y) / 30.0, T / 2.0])
        mask.append(p in after)
        target.append([after[p][0] - x, after[p][1] - y] if p in after else [0.0, 0.0])
    return dict(ids=ids, nodes=np.array(nodes, np.float32), xy=np.array([pos[p] for p in ids], np.float32),
                target=np.array(target, np.float32) / TARGET_SCALE, mask=np.array(mask), match_id=sc["match_id"])


def collate(graphs, mirror=False):
    b, n = len(graphs), pg.MAX_N
    nodes = np.zeros((b, n, len(NODE_FEATURES)), np.float32)
    xy, target = np.zeros((b, n, 2), np.float32), np.zeros((b, n, 2), np.float32)
    node_mask, mask = np.zeros((b, n), bool), np.zeros((b, n), bool)
    for i, g in enumerate(graphs):
        k = len(g["ids"])
        nodes[i, :k], xy[i, :k], target[i, :k] = g["nodes"], g["xy"], g["target"]
        node_mask[i, :k], mask[i, :k] = True, g["mask"]
    if mirror:
        flip = np.random.rand(b) < 0.5
        for c in _MIRROR:
            nodes[flip, :, c] *= -1
        xy[flip, :, 1] *= -1
        target[flip, :, 1] *= -1
    t = torch.from_numpy
    return dict(nodes=t(nodes), xy=t(xy), target=t(target), node_mask=t(node_mask), mask=t(mask))


class ReactionGNN(nn.Module):
    def __init__(self):
        super().__init__()
        H = pg.HIDDEN
        self.embed = nn.Sequential(nn.Linear(len(NODE_FEATURES), H), nn.GELU(), nn.Linear(H, H))
        self.edge = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, pg.HEADS * LAYERS))
        self.layers = nn.ModuleList(pg.AttentionLayer() for _ in range(LAYERS))
        self.head = nn.Sequential(nn.LayerNorm(H), nn.Linear(H, H), nn.GELU(), nn.Linear(H, 2))

    def forward(self, batch):
        xy = batch["xy"]
        d = xy[:, :, None, :] - xy[:, None, :, :]
        bias = self.edge(torch.cat([d / 30.0, d.norm(dim=-1, keepdim=True) / 30.0], -1)).permute(0, 3, 1, 2)
        h = self.embed(batch["nodes"])
        for i, layer in enumerate(self.layers):
            h = layer(h, bias[:, i * pg.HEADS:(i + 1) * pg.HEADS], batch["node_mask"])
        return self.head(h)


def _loss(model, batch):
    err = ((model(batch) - batch["target"]) ** 2).sum(-1)
    return err[batch["mask"]].mean()


def train(graphs, val):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = ReactionGNN()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    vb = collate(val)
    tr = list(graphs)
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
            v = _loss(model, vb).item()
        if v < best - 1e-5:
            best, best_state, waited = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model.eval(), epoch + 1


@torch.no_grad()
def gnn_moves(model, scenarios):
    """[{player: (x, y)} after T] per scenario."""
    out = []
    for k in range(0, len(scenarios), 256):
        chunk = scenarios[k:k + 256]
        graphs = [make_graph(sc) for sc in chunk]
        pred = model(collate(graphs)).numpy() * TARGET_SCALE
        for i, (sc, g) in enumerate(zip(chunk, graphs)):
            moved = dict(sc["pos"])
            for n, p in enumerate(g["ids"]):
                moved[p] = pr._on_pitch(sc["pos"][p][0] + pred[i, n, 0], sc["pos"][p][1] + pred[i, n, 1])
            out.append(moved)
    return out


def errors(passes, moved):
    """Long table: one row per (pass, player) tracked at the reception, with his group
    and the distance from the prediction to where he was."""
    rows = []
    for sc, mv in zip(passes, moved):
        jx, jy = sc["pos"][sc["receiver"]]
        for p, a in sc["after"].items():
            if p not in mv or sc["team_of"].get(p) is None:
                continue
            e = math.hypot(mv[p][0] - a[0], mv[p][1] - a[1])
            if p == sc["receiver"]:
                g = ["receiver"]
            elif p == sc["passer"]:
                g = ["passer"]
            elif sc["team_of"][p] == sc["team"]:
                g = ["attacker"]
            elif p in sc["keepers"]:
                g = ["goalkeeper"]
            else:
                g = (["defender_near"] if math.hypot(sc["pos"][p][0] - jx, sc["pos"][p][1] - jy) <= pr.NEAR_M else []) \
                    + (["unit"] if p in sc["unit"] else [])
            rows += [dict(match_id=sc["match_id"], group=x, err=e) for x in g]
    return pl.DataFrame(rows)


def shape(passes, moved):
    """Per pass: the defenders' mean distance to their nearest teammate (outfield) and
    the unit's hull area (m^2)."""
    sp, area = [], []
    for sc, mv in zip(passes, moved):
        out = np.array([mv[p] for p in mv if sc["team_of"].get(p) not in (None, sc["team"]) and p not in sc["keepers"]])
        if len(out) >= 2:
            d = np.linalg.norm(out[:, None] - out[None], axis=-1) + np.eye(len(out)) * 1e9
            sp.append(d.min(1).mean())
        hull = pb.convex_hull([tuple(mv[p]) for p in sc["unit"] if p in mv])
        area.append(len(pr._GRID[pr._inside(hull, pr._GRID)]) * pr.CELL_M ** 2 if hull else 0.0)
    return float(np.mean(sp)), float(np.mean(area))


def main():
    torch.set_num_threads(8)
    t0 = time.time()
    dirs = sorted(d for d in pg.DATA_DIR.iterdir() if d.is_dir())
    passes = {}
    for d in dirs:
        passes[int(d.name)] = pr.real_passes(d, pb.load_possessions(d), *pr.match_meta(d))
    matches = sorted(passes)
    fold_of = {m: k % pr.N_FOLDS for k, m in enumerate(matches)}
    allp = [sc for m in matches for sc in passes[m]]
    graphs = {id(sc): make_graph(sc) for sc in allp}
    print(f"{len(allp)} real passes, {len(matches)} matches, {time.time() - t0:.0f} s", flush=True)

    moves = {k: [None] * len(allp) for k in ("frozen", "velocity", "boosting", "gnn")}
    index = {id(sc): i for i, sc in enumerate(allp)}
    for k in range(pr.N_FOLDS):
        test = [sc for sc in allp if fold_of[sc["match_id"]] == k]
        train_m = [m for m in matches if fold_of[m] != k]
        val_m = set(train_m[:N_VAL_MATCHES])
        tr = [graphs[id(sc)] for sc in allp if sc["match_id"] in set(train_m) - val_m]
        va = [graphs[id(sc)] for sc in allp if sc["match_id"] in val_m]
        t1 = time.time()
        model, epochs = train(tr, va)
        boost = pr.fit_reaction([sc for sc in allp if sc["match_id"] in set(train_m)])
        for name, mv in [("frozen", [sc["pos"] for sc in test]), ("velocity", [pr.velocity_moves(sc) for sc in test]),
                         ("boosting", pr.learned_moves(boost, test)), ("gnn", gnn_moves(model, test))]:
            for sc, m in zip(test, mv):
                moves[name][index[id(sc)]] = m
        print(f"fold {k + 1}/{pr.N_FOLDS}: {len(tr)} training passes, {len(test)} test, {epochs} epochs, "
              f"{time.time() - t1:.0f} s", flush=True)

    err = pl.concat([errors(allp, mv).with_columns(model=pl.lit(name)) for name, mv in moves.items()])
    summary = (err.group_by("model", "group").agg(n=pl.len(), mean_m=pl.col("err").mean(), median_m=pl.col("err").median(),
                                                   p90_m=pl.col("err").quantile(0.9))
               .sort("group", "mean_m"))
    pl.Config.set_tbl_rows(40)
    pl.Config.set_tbl_width_chars(200)
    print("\nposition error at the reception (m), cross-validated over whole matches:")
    print(summary)
    summary.write_csv(pr.OUT_DIR / "reaction_gnn_errors.csv")

    # GNN - boosting, mean error per group, resampling matches
    rng = np.random.default_rng(SEED)
    per = err.filter(pl.col("model").is_in(["gnn", "boosting"])).group_by("model", "group", "match_id").agg(
        s=pl.col("err").sum(), n=pl.len())
    for g in ["defender_near", "unit", "attacker", "receiver", "passer"]:
        a = per.filter(pl.col("group") == g).pivot(on="model", index="match_id", values=["s", "n"])
        s_g, s_b, n = a["s_gnn"].to_numpy(), a["s_boosting"].to_numpy(), a["n_gnn"].to_numpy()
        diffs = []
        for _ in range(2000):
            i = rng.integers(0, len(n), len(n))
            diffs.append(s_g[i].sum() / n[i].sum() - s_b[i].sum() / n[i].sum())
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        print(f"  {g}: GNN - boosting {s_g.sum() / n.sum() - s_b.sum() / n.sum():+.2f} m [{lo:+.2f}, {hi:+.2f}]")

    actual = [{**sc["pos"], **sc["after"]} for sc in allp]
    print("\nshape at the reception: defenders' mean distance to the nearest teammate (m), unit hull area (m^2)")
    for name, mv in [("actual", actual)] + list(moves.items()):
        sp, area = shape(allp, mv)
        print(f"  {name:9s} spacing {sp:5.2f}  unit hull {area:6.0f}")
    print(f"done, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
