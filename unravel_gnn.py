"""EXPERIMENT: the unravelsports way (unravel 1.2.1's SoccerGraphConverter defaults and
PyGCrystalGraphClassifier) against our two networks, on the same samples and folds.

Graph (SoccerGraphConverter defaults), positions flipped so the carrier's team attacks +x:
  nodes   every player plus the ball
  node features (15, the converter's default_node_feature_funcs, normalisations as in
          unravel.utils.features.builtin, including their quirks):
            x_normed, y_normed                 (x - x_min) / pitch length, same for y
            speeds_normed                      speed / 12 m/s (ball: / 28), clipped to [0, 1]
            velocity_components_2d_normed (2)  sin and cos of the velocity angle *after* it
                                               is scaled to [0, 1], each mapped to (v + 1) / 2
            distance_to_goal_normed            to the middle of the goal attacked, / pitch diagonal
            distance_to_ball_normed            / pitch diagonal
            is_possession_team                 1, else 0.1 (the ball 0.1)
            is_gk, is_ball, is_ball_carrier    1, else 0.1
            angle_to_goal_components_2d (2)    sin, cos of the direction to goal, (v + 1) / 2
            angle_to_ball_components_2d (2)    sin, cos of the direction to the ball, (v + 1) / 2
  edges   adjacency_matrix_type="split_by_team" (each team fully connected within itself,
          self-loops included, no edges between the teams), adjacency_matrix_connect_type=
          "ball" (the ball connected to everyone), self_loop_ball=True
  edge features (6, default_edge_feature_funcs), for the edge i -> j:
            distances_between_players_normed   / pitch diagonal
            speed_difference_normed            max(v_j - v_i, 0) / max speed (negative
                                               differences come out 0 in unravel)
            angle_between_players_normed (2)   cos, sin of the direction p_i - p_j, (v + 1) / 2
            velocity_difference_normed (2)     cos, sin of the angle between p_i - p_j and
                                               v_j - v_i, (v + 1) / 2
Model (PyGCrystalGraphClassifier): node and edge features projected to 128, 3 CGConv
layers (crystal graph convolution: x_i += sum_j sigmoid(W_f z_ij) * softplus(W_s z_ij),
z_ij = [x_i, x_j, e_ij]), then dense 128 -> relu -> dropout 0.5 -> 128 -> relu -> dropout
-> output. Trained as their Lightning wrapper: Adam (lr 1e-3, no weight decay), halving
the learning rate after 3 epochs without improvement; plus our early stopping on 2
training matches, so both sides choose their epochs the same way. No mirroring (theirs
does not augment).

Two tasks, each against our network on the same matches and folds (N_FOLDS folds of whole
matches of the 18 without pose data):
  pass     pass_gnn's sample and labels: P(pass goes to teammate j), P(it fails). The
           unravel model is graph-level, so here its node embeddings after the CGConv
           layers are read per node, [node, mean over the graph] -> the dense layers -> a
           choice logit and a failure logit; softmax over the carrier's teammates. Scored
           on the held-out own-half passes against pass_gnn.
  loss     ball_loss_gnn's sample and targets (any loss; on the ball, no pass): the
           classifier as published (mean pooling, graph-level). Against ball_loss_gnn and
           the tracking GAM.
Differences: unravel minus ours, 95% intervals from resampling whole matches.
Smoothness (the press credit moves one defender at a time): each opponent within 30 m of
the carrier moved 1 m, |change| in sum_j w_j q_j (pass) and in P(on the ball) (loss).

Outputs (outputs/unravel_gnn/): unravel_gnn_cv_scores.csv, unravel_gnn_smoothness.csv.

    python unravel_gnn.py
"""
import json
import math
import time
import warnings

import numpy as np
import polars as pl
import torch
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.nn import CGConv, global_mean_pool
from torch_geometric.utils import softmax as segment_softmax

import ball_loss_gnn as bln
import ball_loss_tracking_gam as blg
import pass_gnn as pg

OUT_DIR = pg.OUT_DIR.parent / "unravel_gnn"
SEED = 0
L, W = 105.0, 68.0
DIAG = math.hypot(L, W)
GOAL = np.array([L / 2, 0.0])
MAX_PLAYER_SPEED, MAX_BALL_SPEED = 12.0, 28.0
OFF = 0.1                       # unravel's 0.1 for "no" in the indicator features
CHANNELS, N_LAYERS, DROP = 128, 3, 0.5
N_FOLDS = pg.N_FOLDS
N_BOOT = 1000
SMOOTH = 300


# --- the unravel graph ------------------------------------------------------------------
def _sc(v):
    return (v + 1) / 2


def _norm_angle(a):
    return (a + np.pi) / (2 * np.pi)


def unravel_graph(ids, pos, vel, ball, ball_v, team_of, keepers, carrier, team):
    """torch_geometric Data for one moment: nodes = `ids` (players, in this order) + the
    ball; pos / vel {player: (x, y)} attacking +x; ball / ball_v (x, y) or None."""
    P = np.array([pos[p] for p in ids] + [ball if ball is not None else pos[carrier]], float)
    V = np.array([vel.get(p, (0.0, 0.0)) for p in ids] + [ball_v], float)
    n = len(ids)
    is_ball = np.zeros(n + 1, bool); is_ball[n] = True
    att = np.array([team_of.get(p) == team for p in ids] + [False])
    speed = np.hypot(V[:, 0], V[:, 1])
    max_sp = np.where(is_ball, MAX_BALL_SPEED, MAX_PLAYER_SPEED)
    vang = _norm_angle(np.arctan2(V[:, 1], V[:, 0]))            # unravel takes sin / cos of this
    to_goal, to_ball = GOAL - P, P[n] - P
    ag, ab = np.arctan2(to_goal[:, 1], to_goal[:, 0]), np.arctan2(to_ball[:, 1], to_ball[:, 0])
    x = np.column_stack([
        (P[:, 0] + L / 2) / L, (P[:, 1] + W / 2) / W,
        np.clip(speed / max_sp, 0, 1),
        _sc(np.sin(vang)), _sc(np.cos(vang)),
        np.hypot(*to_goal.T) / DIAG, np.hypot(*to_ball.T) / DIAG,
        np.where(att, 1.0, OFF),
        np.where([p in keepers for p in ids] + [False], 1.0, OFF),
        np.where(is_ball, 1.0, OFF),
        _sc(np.sin(ag)), _sc(np.cos(ag)), _sc(np.sin(ab)), _sc(np.cos(ab)),
        np.where([p == carrier for p in ids] + [False], 1.0, OFF),
    ])
    # adjacency: split_by_team (+ self-loops), the ball to everyone and to itself
    A = (att[:, None] == att[None, :]) & ~is_ball[:, None] & ~is_ball[None, :]
    A |= is_ball[:, None] | is_ball[None, :]
    src, dst = np.nonzero(A)                                    # edge i -> j as unravel's (i, j)
    d = P[:, None, :] - P[None, :, :]                           # p_i - p_j
    dv = V[None, :, :] - V[:, None, :]                          # v_j - v_i
    dist = np.hypot(d[..., 0], d[..., 1])
    sp_diff = np.clip((speed[None, :] - speed[:, None]) / max_sp[:, None], 0, 1)
    ang = np.arctan2(d[..., 1], d[..., 0])
    nd, nv = np.linalg.norm(d, axis=-1), np.linalg.norm(dv, axis=-1)
    cos_between = np.where((nd > 0) & (nv > 0), (d * dv).sum(-1) / np.maximum(nd * nv, 1e-12), 0.0)
    between = np.arccos(np.clip(cos_between, -1, 1))
    e = np.stack([dist / DIAG, sp_diff, _sc(np.cos(ang)), _sc(np.sin(ang)),
                  _sc(np.cos(between)), _sc(np.sin(between))], -1)[src, dst]
    # edge_index as unravel's converter builds it: the non-zero (row, column) pairs of A
    return Data(x=torch.tensor(x, dtype=torch.float32),
                edge_index=torch.tensor(np.stack([src, dst]), dtype=torch.long),
                edge_attr=torch.tensor(e, dtype=torch.float32))


def read_ball(path, wanted):
    """{frame: (x, y) or None} for the wanted frames."""
    out = {}
    with open(path) as fh:
        for line in fh:
            frame = int(line[10:line.index(",", 10)])
            if frame in wanted:
                b = json.loads(line).get("ball_data") or {}
                out[frame] = (b["x"], b["y"]) if b.get("x") is not None else None
    return out


def ball_state(balls, t, s):
    """Ball position and velocity (over pass_gnn.VEL_WINDOW_S) at frame t, flipped by s."""
    b, bp = balls.get(t), balls.get(t - pg.VEL_LAG)
    if b is None:
        return None, (0.0, 0.0)
    v = (0.0, 0.0) if bp is None else tuple(
        float(np.clip(s * (a - c) / pg.VEL_WINDOW_S, -MAX_BALL_SPEED, MAX_BALL_SPEED)) for a, c in zip(b, bp))
    return (s * b[0], s * b[1]), v


# --- samples ------------------------------------------------------------------------------
def pass_samples():
    """pass_gnn's graphs (whole pitch, 18 matches) with an unravel graph for each."""
    out = []
    for d in sorted(pg.DATA_DIR.iterdir()):
        if not d.is_dir() or int(d.name) in pg.POSE_MATCHES:
            continue
        info = {r["event_id"]: (r["frame_end"], r["flip"])
                for r in pg.load_passes(d, own_half_only=False).iter_rows(named=True)}
        gs = pg.load_match(d)
        ts = {info[g["event_id"]][0] - pg.SNAPSHOT_LAG - k for g in gs for k in (0, pg.VEL_LAG)}
        balls = read_ball(d / f"{d.name}_tracking_extrapolated.jsonl", ts)
        for g in gs:
            fe, flip = info[g["event_id"]]
            ball, bv = ball_state(balls, fe - pg.SNAPSHOT_LAG, -1.0 if flip else 1.0)
            r = g["raw"]
            g["raw"] = r | dict(ball=ball, ball_v=bv)
            u = unravel_graph(g["ids"], r["pos"], r["vel"], ball, bv, r["team_of"], r["keepers"], r["passer"], r["team_id"])
            u.opt = torch.tensor(np.append(g["opt"], False))
            u.target, u.failed = torch.tensor([g["target"]]), torch.tensor([float(g["failed"])])
            g["u"] = u
            out.append(g)
    return out


def loss_samples():
    """ball_loss_gnn's table and graphs with an unravel graph for each."""
    df, graphs = bln.build()
    for m in df["match_id"].unique().sort():
        d = blg.DATA_DIR / str(m)
        side = dict(pl.read_csv(d / f"{m}_dynamic_events.csv", infer_schema_length=100_000)
                    .select("event_id", "attacking_side").iter_rows())
        idx = [i for i, r in enumerate(df.iter_rows(named=True)) if r["match_id"] == m]
        fe = df["frame_end"].to_list()
        ev = df["event_id"].to_list()
        balls = read_ball(d / f"{m}_tracking_extrapolated.jsonl",
                          {fe[i] - bln.LEAD - k for i in idx for k in (0, pg.VEL_LAG)})
        for i in idx:
            g, r = graphs[i], graphs[i]["raw"]
            ball, bv = ball_state(balls, fe[i] - bln.LEAD, -1.0 if side.get(ev[i]) == "right_to_left" else 1.0)
            r.update(ball=ball, ball_v=bv)
            vel = _vel(r["pos"], r["prev"])
            g["u"] = unravel_graph(g["ids"], r["pos"], vel, ball, bv, r["team_of"], r["keepers"], r["carrier"], r["team"])
            g["u"].y = torch.tensor(g["y"])[None, :]
    return df, graphs


def _vel(pos, prev):
    return {p: tuple(float(np.clip((a - b) / pg.VEL_WINDOW_S, -pg.MAX_SPEED, pg.MAX_SPEED))
                     for a, b in zip(pos[p], prev[p])) if p in prev else (0.0, 0.0) for p in pos}


# --- the model ----------------------------------------------------------------------------
class UnravelNet(nn.Module):
    """PyGCrystalGraphClassifier; mode "graph" as published (mean pool -> dense), mode
    "node" reads each node ([node, graph mean] -> the same dense layers) for passes."""

    def __init__(self, n_node, n_edge, n_out, mode):
        super().__init__()
        self.mode = mode
        self.input_projection = nn.Linear(n_node, CHANNELS)
        self.edge_projection = nn.Linear(n_edge, CHANNELS)
        self.convs = nn.ModuleList(CGConv(CHANNELS, dim=CHANNELS) for _ in range(N_LAYERS))
        self.dense1 = nn.Linear(CHANNELS if mode == "graph" else 2 * CHANNELS, CHANNELS)
        self.dropout = nn.Dropout(DROP)
        self.dense2 = nn.Linear(CHANNELS, CHANNELS)
        self.dense3 = nn.Linear(CHANNELS, n_out)

    def forward(self, b):
        x, e = self.input_projection(b.x), self.edge_projection(b.edge_attr)
        for conv in self.convs:
            x = conv(x, b.edge_index, e)
        pooled = global_mean_pool(x, b.batch)
        h = pooled if self.mode == "graph" else torch.cat([x, pooled[b.batch]], -1)
        h = self.dropout(F.relu(self.dense1(h)))
        h = self.dropout(F.relu(self.dense2(h)))
        return self.dense3(h)               # logits (graph: per graph; node: per node)


def _pass_terms(model, b):
    """(log P(choice) of the target, failure logit of the target) per graph."""
    out = model(b)
    choice, fail = out[:, 0], out[:, 1]
    opt = b.opt
    logp = torch.full_like(choice, -1e9)
    logp[opt] = torch.log(segment_softmax(choice[opt], b.batch[opt]) + 1e-12)
    tgt = b.ptr[:-1] + b.target
    return logp[tgt], fail[tgt]


def _loss(model, b, task):
    if task == "pass":
        logp, fail = _pass_terms(model, b)
        return -logp.mean() + F.binary_cross_entropy_with_logits(fail, b.failed)
    return F.binary_cross_entropy_with_logits(model(b), b.y)


def train(data, train_idx, val_idx, task, seed=SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr = [data[i] for i in train_idx]
    n_node, n_edge = tr[0].x.shape[1], tr[0].edge_attr.shape[1]
    model = UnravelNet(n_node, n_edge, 2, "node" if task == "pass" else "graph")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
    val = Batch.from_data_list([data[i] for i in val_idx])
    best, best_state, waited = float("inf"), None, 0
    for epoch in range(pg.MAX_EPOCHS):
        model.train()
        np.random.shuffle(tr)
        for k in range(0, len(tr), pg.BATCH):
            opt.zero_grad()
            _loss(model, Batch.from_data_list(tr[k:k + pg.BATCH]), task).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = _loss(model, val, task).item()
        sched.step(v)
        if v < best - 1e-4:
            best, best_state, waited = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            waited += 1
            if waited >= pg.PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, epoch + 1


@torch.no_grad()
def predict_pass(model, data):
    """(w, q) per graph over its options, in node order (as pass_gnn.predict)."""
    out = []
    for k in range(0, len(data), 512):
        b = Batch.from_data_list(data[k:k + 512])
        o = model(b)
        opt = b.opt
        w = torch.zeros(len(o))
        w[opt] = segment_softmax(o[opt, 0], b.batch[opt])
        q = torch.sigmoid(o[:, 1])
        for i in range(b.num_graphs):
            sl = slice(b.ptr[i], b.ptr[i + 1])
            m = opt[sl]
            out.append((w[sl][m].numpy(), q[sl][m].numpy()))
    return out


@torch.no_grad()
def predict_graph(model, data):
    return np.concatenate([torch.sigmoid(model(Batch.from_data_list(data[k:k + 512]))).numpy()
                           for k in range(0, len(data), 512)])


# --- evaluation ---------------------------------------------------------------------------
def boot(y, a, b, matches, metric, rng):
    """95% interval of metric(b) - metric(a), resampling whole matches."""
    uniq = np.unique(matches)
    idx = {m: np.flatnonzero(matches == m) for m in uniq}
    out = []
    for _ in range(N_BOOT):
        sel = np.concatenate([idx[m] for m in rng.choice(uniq, len(uniq))])
        try:
            out.append(metric(y[sel], b[sel]) - metric(y[sel], a[sel]))
        except ValueError:
            continue
    return np.percentile(out, [2.5, 97.5])


def ll(y, p):
    return log_loss(y, np.clip(p, 1e-4, 1 - 1e-4), labels=[0, 1])


def nll(_, p):
    return float(-np.log(np.clip(p, 1e-6, 1)).mean())


def moved_scenes(pos, prev_or_vel, carrier, team_of, team, rng, keep_vel):
    """[(pos, prev or vel)] with each opponent within 30 m of the carrier moved 1 m."""
    cx, cy = pos[carrier]
    out = []
    for o, (x, y) in pos.items():
        if team_of.get(o) == team or math.hypot(x - cx, y - cy) > 30:
            continue
        a = rng.uniform(0, 2 * math.pi)
        dx, dy = math.cos(a), math.sin(a)
        moved = {**pos, o: (x + dx, y + dy)}
        if keep_vel:
            out.append((moved, prev_or_vel))
        else:
            prev = prev_or_vel
            out.append((moved, {**prev, o: (prev[o][0] + dx, prev[o][1] + dy)} if o in prev else prev))
    return out


def run_pass(rng):
    t0 = time.time()
    samples = pass_samples()
    print(f"pass task: {len(samples)} passes, {time.time() - t0:.0f} s", flush=True)
    matches = sorted({g["match_id"] for g in samples})
    data = [g["u"] for g in samples]
    res = {k: [] for k in ("m", "y", "ours_p", "ours_top1", "ours_q", "unr_p", "unr_top1", "unr_q")}
    smooth = []
    for k in range(N_FOLDS):
        test_m = set(matches[k::N_FOLDS])
        val_m = set([m for m in matches if m not in test_m][:pg.N_VAL_MATCHES])
        tr = [i for i, g in enumerate(samples) if g["match_id"] not in test_m | val_m]
        va = [i for i, g in enumerate(samples) if g["match_id"] in val_m]
        te_ = [i for i, g in enumerate(samples) if g["match_id"] in test_m and g["own_half"]]
        t1 = time.time()
        ours, e1 = pg.train(samples, tr, va)
        unr, e2 = train(data, tr, va, "pass")
        test = [samples[i] for i in te_]
        for g, (w, q), (w2, q2) in zip(test, pg.predict(ours, test), predict_pass(unr, [g["u"] for g in test])):
            ti = list(np.flatnonzero(g["opt"])).index(g["target"])
            res["m"].append(g["match_id"]); res["y"].append(g["failed"])
            res["ours_p"].append(w[ti]); res["ours_top1"].append(int(np.argmax(w) == ti)); res["ours_q"].append(q[ti])
            res["unr_p"].append(w2[ti]); res["unr_top1"].append(int(np.argmax(w2) == ti)); res["unr_q"].append(q2[ti])
        for g in [test[i] for i in rng.choice(len(test), min(SMOOTH // N_FOLDS, len(test)), replace=False)]:
            r = g["raw"]
            scenes = [(r["pos"], r["vel"])] + moved_scenes(r["pos"], r["vel"], r["passer"], r["team_of"], r["team_id"], rng, True)
            gs = [pg.make_graph(p, v, r["team_of"], r["keepers"], r["passer"], r["team_id"]) for p, v in scenes]
            us = []
            for p, v in scenes:
                u = unravel_graph(g["ids"], p, v, r["ball"], r["ball_v"], r["team_of"], r["keepers"], r["passer"], r["team_id"])
                u.opt = torch.tensor(np.append(g["opt"], False))
                us.append(u)
            a = [float(w @ q) for w, q in pg.predict(ours, gs)]
            b = [float(w @ q) for w, q in predict_pass(unr, us)]
            smooth += [dict(task="pass sum w q", ours=abs(a[i] - a[0]), unravel=abs(b[i] - b[0])) for i in range(1, len(a))]
        print(f"  fold {k + 1}/{N_FOLDS}: {len(tr)} training, {len(te_)} test, epochs ours {e1} unravel {e2}, "
              f"{time.time() - t1:.0f} s", flush=True)
    r = {k: np.array(v) for k, v in res.items()}
    rows = []
    for name, p, top1, q in [("ours (pass_gnn)", r["ours_p"], r["ours_top1"], r["ours_q"]),
                             ("unravel", r["unr_p"], r["unr_top1"], r["unr_q"])]:
        rows.append(dict(task="pass choice", model=name, n=len(p), log_loss=nll(None, p), top1=top1.mean(), auc=None, brier=None))
        rows.append(dict(task="pass failure", model=name, n=len(q), log_loss=ll(r["y"], q), top1=None,
                         auc=roc_auc_score(r["y"], q), brier=brier_score_loss(r["y"], q)))
    diffs = dict(choice_log_loss=boot(r["y"], r["ours_p"], r["unr_p"], r["m"], nll, rng),
                 failure_auc=boot(r["y"], r["ours_q"], r["unr_q"], r["m"], roc_auc_score, rng),
                 failure_log_loss=boot(r["y"], r["ours_q"], r["unr_q"], r["m"], ll, rng))
    return rows, diffs, smooth


def run_loss(rng):
    t0 = time.time()
    df, graphs = loss_samples()
    print(f"loss task: {len(graphs)} possessions, {time.time() - t0:.0f} s", flush=True)
    X = df.select(blg.FEATURES).to_numpy()
    matches = df["match_id"].to_numpy()
    order = sorted(set(matches))
    data = [g["u"] for g in graphs]
    oof = {t: {m: np.zeros(len(df)) for m in ("ours (ball_loss_gnn)", "unravel", "GAM")} for t in bln.TARGETS}
    smooth = []
    rows_all = df.to_dicts()
    for k in range(N_FOLDS):
        test_m = set(order[k::N_FOLDS])
        val_m = set([m for m in order if m not in test_m][:pg.N_VAL_MATCHES])
        te_ = np.isin(matches, list(test_m))
        tr = [i for i in range(len(df)) if matches[i] not in test_m | val_m]
        va = [i for i in range(len(df)) if matches[i] in val_m]
        t1 = time.time()
        ours, e1 = bln.train(graphs, tr, va)
        unr, e2 = train(data, tr, va, "loss")
        ti = np.flatnonzero(te_)
        po, pu = bln.predict(ours, [graphs[i] for i in ti]), predict_graph(unr, [data[i] for i in ti])
        gams = {}
        for j, t in enumerate(bln.TARGETS):
            y = df[t].to_numpy()
            gams[t] = bln.fit_gam(X[~te_], y[~te_])
            oof[t]["ours (ball_loss_gnn)"][te_], oof[t]["unravel"][te_] = po[:, j], pu[:, j]
            oof[t]["GAM"][te_] = gams[t].predict_proba(X[te_])
        j = bln.TARGETS.index("on_ball")
        for i in rng.choice(ti, min(SMOOTH // N_FOLDS, len(ti)), replace=False):
            g, r = graphs[i], graphs[i]["raw"]
            scenes = [(r["pos"], r["prev"])] + moved_scenes(r["pos"], r["prev"], r["carrier"], r["team_of"], r["team"], rng, False)
            a = bln.predict(ours, [bln.graph(p, q, r["team_of"], r["keepers"], r["carrier"], r["team"]) for p, q in scenes])[:, j]
            b = predict_graph(unr, [unravel_graph(g["ids"], p, _vel(p, q), r["ball"], r["ball_v"], r["team_of"], r["keepers"],
                                                  r["carrier"], r["team"]) for p, q in scenes])[:, j]
            c = gams["on_ball"].predict_proba(np.array([bln.gam_features(p, q, r["team_of"], r["carrier"], r["team"],
                                                                         rows_all[i]["x"], rows_all[i]["y"]) for p, q in scenes]))
            smooth += [dict(task="P(on the ball)", ours=abs(a[s] - a[0]), unravel=abs(b[s] - b[0]), gam=abs(c[s] - c[0]))
                       for s in range(1, len(scenes))]
        print(f"  fold {k + 1}/{N_FOLDS}: {len(tr)} training, {te_.sum()} test, epochs ours {e1} unravel {e2}, "
              f"{time.time() - t1:.0f} s", flush=True)
    rows, diffs = [], {}
    for t in bln.TARGETS:
        y = df[t].to_numpy()
        for name, p in oof[t].items():
            rows.append(dict(task=f"loss: {t}", model=name, n=len(y), log_loss=ll(y, p), top1=None,
                             auc=roc_auc_score(y, p), brier=brier_score_loss(y, p)))
        diffs[f"{t}_auc"] = boot(y, oof[t]["ours (ball_loss_gnn)"], oof[t]["unravel"], matches, roc_auc_score, rng)
        diffs[f"{t}_log_loss"] = boot(y, oof[t]["ours (ball_loss_gnn)"], oof[t]["unravel"], matches, ll, rng)
    return rows, diffs, smooth


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(SEED)
    rows, smooth = [], []
    for run in (run_loss, run_pass):
        r, diffs, s = run(rng)
        rows += r
        smooth += s
        print(pl.DataFrame(r))
        for k, (lo, hi) in diffs.items():
            print(f"  unravel - ours, {k}: 95% interval [{lo:+.4f}, {hi:+.4f}]")
    pl.DataFrame(rows).write_csv(OUT_DIR / "unravel_gnn_cv_scores.csv")
    sm = pl.DataFrame(smooth, infer_schema_length=None)
    print("change when one opponent within 30 m moves 1 m:")
    print(sm.group_by("task").agg(pl.len().alias("moves"), *[pl.col(c).quantile(q).alias(f"{c}_p{int(100 * q)}")
                                                              for c in ("ours", "unravel", "gam") if c in sm.columns
                                                              for q in (0.5, 0.95, 0.99)]))
    sm.write_csv(OUT_DIR / "unravel_gnn_smoothness.csv")


if __name__ == "__main__":
    main()
