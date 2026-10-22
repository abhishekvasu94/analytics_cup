"""Logistic GAM for the probability of losing the ball in a team's own half, from
where the player on the ball releases it and pressure measured from tracking data.

Sample: every SkillCorner `player_possession` event that ends in the team's own
half, from the open-data matches *without* pose data (POSE_MATCHES are left out
entirely). Location: where the player in possession was when his possession
ended (x_end, y_end); the event coordinates are already oriented so the team in
possession attacks towards +x, and are rescaled to a 105 x 68 m pitch.

Loss (target = 1) if any of:
  - the next player possession in the period belongs to the opponent
    (risky pass intercepted, hopeful long ball won by the opponent, ...);
  - the ball goes out of play: throw-in, corner or goal kick, whoever restarts;
  - SkillCorner ends the possession as `possession_loss` (dispossessed / lost
    control), even if a teammate recovers the loose ball;
  - a long ball (SkillCorner pass_range "long", 30 m+) that a teammate receives
    but has to contest: an opponent engages the receiver from DUEL_WINDOW_S
    around the reception and gets within DUEL_RADIUS_M of him.
`loss_reason` records which rule fired first.
Dropped: the last possession of each period (no next possession), possessions
followed by a goal or penalty, and everything that came from a set piece. A
spell of possession starts whenever the team on the ball changes or play
restarts; a spell is a set-piece spell when it starts with a restart (goal kick,
free kick, throw-in, corner, kick-off, by either team) and all its possessions
are dropped.

Pressure, from the SkillCorner tracking (10 fps), on the player in possession at
PRESSURE_LEAD_S before his possession ends. Measuring before the release keeps a
tackle that ends the possession from also counting as pressure:
  nearest_m   distance to the closest opponent (capped at CAP_M)
  closing_ms  how fast that opponent closed the gap over the previous
              CLOSING_WINDOW_S (m/s, positive = getting closer)
  n_within_5  opponents within 5 m (0, 1, 2, 3+)

  logit P(loss) = te(x from own goal line, |y|) + s(nearest_m) + s(closing_ms) + f(n_within_5)

Smoothing strength is chosen by pygam's UBRE grid search; the model is scored
with leave-one-match-out cross-validation against the base rate.

Outputs (outputs/ball_loss/): tracking_pressure.csv (features per possession),
tracking_gam_cv_scores.csv, ball_loss_tracking_gam.png (pitch surfaces for
typical pressure situations) and ball_loss_tracking_terms.png (each pressure term).

    python ball_loss_tracking_gam.py
"""
import json
import math
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import Normalize
from mplsoccer import Pitch
from pygam import LogisticGAM, f, s, te
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

DATA_DIR = Path("/Users/abhishekvasu/Documents/workspace/opendata/data/matches")
OUT_DIR = Path(__file__).resolve().parent / "outputs" / "ball_loss"
POSE_MATCHES = {1925299, 1996435}          # excluded: kept for the pose analysis

PITCH_LENGTH, PITCH_WIDTH = 105.0, 68.0
HALF = PITCH_LENGTH / 2
OUT_OF_PLAY = ["throw_in_for", "throw_in_against", "corner_against", "goal_kick_for"]
DROP_AFTER = ["goal_for", "goal_against", "penalty_for", "penalty_against"]
DUEL_WINDOW_S = (-1.5, 1.0)                # engagement start relative to the long ball's reception
DUEL_RADIUS_M = 2.0                        # engaging opponent at least this close = a duel
FPS = 10
PRESSURE_LEAD_S = 0.5       # pressure is measured this long before the possession ends
CLOSING_WINDOW_S = 0.4      # closing speed = change in distance over this window
CAP_M = 15.0                # nearest-opponent distance cap
MAX_CLOSING_MS = 10.0       # |closing speed| cap, against tracking noise
LAMS = np.logspace(-3, 3, 7)
FEATURES = ["x_from_goal", "abs_y", "nearest_m", "closing_ms", "n_within_5"]


def gam_terms():
    return te(0, 1, n_splines=[8, 6]) + s(2, n_splines=8) + s(3, n_splines=8) + f(4)


# --- possessions and losses ------------------------------------------------------------
def load_match(match_dir: Path) -> pl.DataFrame:
    match_id = int(match_dir.name)
    meta = json.loads((match_dir / f"{match_id}_match.json").read_text())
    ev = pl.read_csv(match_dir / f"{match_id}_dynamic_events.csv", infer_schema_length=100_000)
    pp = (ev.filter(pl.col("event_type") == "player_possession")
          .sort("frame_start")
          .with_columns(next_team=pl.col("team_id").shift(-1).over("period"),
                        next_player=pl.col("player_id").shift(-1).over("period"),
                        next_start=pl.col("frame_start").shift(-1).over("period")))
    # Long balls into a duel: an opponent engages the receiver around the reception
    # and gets within DUEL_RADIUS_M of him.
    engagements = ev.filter(pl.col("event_type") == "on_ball_engagement").select(
        pl.col("player_in_possession_id").alias("next_player"),
        pl.col("frame_start").alias("eng_start"), "interplayer_distance_min")
    duels = (pp.filter(pl.col("pass_range") == "long", pl.col("next_team") == pl.col("team_id"))
             .select("event_id", "next_player", "next_start")
             .join(engagements, on="next_player")
             .filter(((pl.col("eng_start") - pl.col("next_start")) / FPS)
                     .is_between(*DUEL_WINDOW_S),
                     pl.col("interplayer_distance_min") <= DUEL_RADIUS_M)
             .select("event_id").unique())
    pp = pp.with_columns(long_ball_duel=pl.col("event_id").is_in(duels["event_id"].implode()))
    # Set-piece spells: a spell starts at a change of team or a restart; the first
    # spell of each period starts with the kick-off.
    restart = pl.col("game_interruption_before").is_not_null()
    new_spell = (pl.col("team_id") != pl.col("team_id").shift(1).over("period")).fill_null(True) | restart
    pp = (pp.with_columns(spell=new_spell.cast(pl.Int32).cum_sum().over("period"))
            .with_columns(from_set_piece=(restart | (pl.col("spell") == 1)).first().over("period", "spell")))
    return pp.select(
        pl.lit(match_id).alias("match_id"), "event_id", "period", "frame_start", "frame_end",
        "player_id", "team_id", "next_team", "end_type", "pass_range", "long_ball_duel",
        "game_interruption_after", "from_set_piece",
        # coordinates are already in the team-attacks-+x frame; rescale to 105 x 68
        x=pl.col("x_end") * PITCH_LENGTH / meta["pitch_length"],
        y=pl.col("y_end") * PITCH_WIDTH / meta["pitch_width"],
    )


def label_losses(df: pl.DataFrame) -> pl.DataFrame:
    """Add loss_reason (first rule that fires, else null) and loss (0/1) to
    load_match rows."""
    interruption = pl.col("game_interruption_after")
    return (df.with_columns(loss_reason=pl.when(pl.col("next_team") != pl.col("team_id")).then(pl.lit("opponent_possession"))
                            .when(interruption.is_in(OUT_OF_PLAY).fill_null(False)).then(pl.lit("out_of_play"))
                            .when(pl.col("end_type") == "possession_loss").then(pl.lit("dispossessed"))
                            .when(pl.col("long_ball_duel")).then(pl.lit("long_ball_duel")))
              .with_columns(loss=pl.col("loss_reason").is_not_null().cast(pl.Int8)))


def possessions() -> pl.DataFrame:
    """Own-half open-play possessions with their loss label."""
    df = pl.concat([load_match(d) for d in sorted(DATA_DIR.iterdir())
                    if d.is_dir() and int(d.name) not in POSE_MATCHES])
    interruption = pl.col("game_interruption_after")
    return (label_losses(df.filter(pl.col("x") <= 0,                     # own half
                                   pl.col("next_team").is_not_null(),
                                   ~pl.col("from_set_piece"),
                                   ~interruption.is_in(DROP_AFTER).fill_null(False)))
            .with_columns(x_from_goal=pl.col("x") + HALF, abs_y=pl.col("y").abs()))


# --- tracking pressure -----------------------------------------------------------------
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


def pressure_at(frames: dict, t: int, carrier: int, opponents: set):
    """(nearest_m, closing_ms, n_within_5) on `carrier` at frame t, or None."""
    now = frames.get(t)
    if not now or carrier not in now:
        return None
    cx, cy = now[carrier]
    dist = {o: math.hypot(now[o][0] - cx, now[o][1] - cy) for o in now if o in opponents}
    if not dist:
        return None
    closest = min(dist, key=dist.get)
    closing = 0.0
    before = frames.get(t - round(CLOSING_WINDOW_S * FPS))
    if before and carrier in before and closest in before:
        (bx, by), (ox, oy) = before[carrier], before[closest]
        closing = (math.hypot(ox - bx, oy - by) - dist[closest]) / CLOSING_WINDOW_S
    return (min(dist[closest], CAP_M), float(np.clip(closing, -MAX_CLOSING_MS, MAX_CLOSING_MS)),
            sum(d <= 5.0 for d in dist.values()))


def tracking_pressure(df: pl.DataFrame) -> pl.DataFrame:
    """nearest_m, closing_ms and n_within_5 for every (match_id, event_id) in `df`,
    PRESSURE_LEAD_S before the possession ends."""
    rows = []
    lead, window = round(PRESSURE_LEAD_S * FPS), round(CLOSING_WINDOW_S * FPS)
    for match_id in df["match_id"].unique().sort():
        d = DATA_DIR / str(match_id)
        meta = json.loads((d / f"{match_id}_match.json").read_text())
        team_of = {p["id"]: p["team_id"] for p in meta["players"]}
        ev = df.filter(pl.col("match_id") == match_id)
        wanted = {fe - lead - k for fe in ev["frame_end"] for k in (0, window)}
        frames = read_frames(d / f"{match_id}_tracking_extrapolated.jsonl", wanted)
        for r in ev.iter_rows(named=True):
            opponents = {p for p, team in team_of.items() if team != r["team_id"]}
            p = pressure_at(frames, r["frame_end"] - lead, r["player_id"], opponents)
            rows.append(dict(match_id=match_id, event_id=r["event_id"],
                             **dict(zip(FEATURES[2:], p or (None, None, None)))))
    return pl.DataFrame(rows, schema=dict(match_id=pl.Int32, event_id=pl.String, nearest_m=pl.Float64,
                                          closing_ms=pl.Float64, n_within_5=pl.Int64))


def build() -> pl.DataFrame:
    df = possessions()
    df = df.join(tracking_pressure(df), on=["match_id", "event_id"], how="left")
    missing = df["nearest_m"].is_null()
    print(f"{missing.sum()} of {len(df)} possessions without tracking for the carrier: dropped")
    return df.filter(~missing).with_columns(pl.col("n_within_5").clip(0, 3))


# --- GAM ------------------------------------------------------------------------------
def fit(X, y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LogisticGAM(gam_terms()).gridsearch(X, y, lam=LAMS, progress=False)


def cross_validate(df: pl.DataFrame) -> pl.DataFrame:
    """Leave-one-match-out log loss, Brier and AUC for the GAM and the base rate."""
    X, y, groups = df.select(FEATURES).to_numpy(), df["loss"].to_numpy(), df["match_id"].to_numpy()
    oof = {"tracking GAM": np.zeros(len(y)), "base rate": np.zeros(len(y))}
    for g in np.unique(groups):
        tr, te_ = groups != g, groups == g
        oof["base rate"][te_] = y[tr].mean()
        oof["tracking GAM"][te_] = fit(X[tr], y[tr]).predict_proba(X[te_])
    rows = []
    for name, p in oof.items():
        p = np.clip(p, 1e-4, 1 - 1e-4)
        rows.append(dict(model=name, log_loss=log_loss(y, p), brier=brier_score_loss(y, p),
                         auc=roc_auc_score(y, p) if p.std() > 0 else 0.5))
    return pl.DataFrame(rows).sort("log_loss")


# --- plots ----------------------------------------------------------------------------
NEAREST_BINS = [(8.0, CAP_M + 1, "nearest opponent 8 m+"), (4.0, 8.0, "nearest opponent 4-8 m"),
                (2.0, 4.0, "nearest opponent 2-4 m"), (0.0, 2.0, "nearest opponent under 2 m")]


def scenarios(df: pl.DataFrame):
    """One typical pressure situation per nearest-opponent band: the band's median
    distance and closing speed and its most common number of opponents within 5 m."""
    out = []
    for lo, hi, label in NEAREST_BINS:
        sub = df.filter(pl.col("nearest_m").is_between(lo, hi, closed="left"))
        out.append(dict(label=label, n=len(sub), observed=sub["loss"].mean(),
                        nearest=sub["nearest_m"].median(), closing=sub["closing_ms"].median(),
                        n5=int(sub["n_within_5"].mode().sort()[0])))
    return out


def plot_surfaces(gam, df: pl.DataFrame, path):
    xs, ys = np.linspace(0, HALF, 106), np.linspace(-PITCH_WIDTH / 2, PITCH_WIDTH / 2, 137)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    levels = np.arange(0, 0.91, 0.05)
    norm = Normalize(0, 0.9)
    pitch = Pitch(pitch_type="custom", pitch_length=PITCH_LENGTH, pitch_width=PITCH_WIDTH,
                  line_color="#444444", line_zorder=3, pad_left=2, pad_right=-HALF + 4)
    fig, axes = plt.subplots(2, 2, figsize=(12, 13))
    fig.subplots_adjust(left=0.02, right=0.88, top=0.89, bottom=0.02, wspace=0.08, hspace=0.16)
    for ax, sc in zip(axes.flat, scenarios(df)):
        pitch.draw(ax=ax)
        X = np.column_stack([gx.ravel(), np.abs(gy.ravel()), np.full(gx.size, sc["nearest"]),
                             np.full(gx.size, sc["closing"]), np.full(gx.size, sc["n5"])])
        z = gam.predict_proba(X).reshape(gx.shape).T
        cf = ax.contourf(xs, ys + PITCH_WIDTH / 2, z, levels=levels, cmap="Reds", norm=norm, zorder=1)
        cl = ax.contour(xs, ys + PITCH_WIDTH / 2, z, levels=levels[::2], colors="black",
                        linewidths=0.5, alpha=0.5, zorder=2)
        ax.clabel(cl, fmt=lambda v: f"{v:.0%}", fontsize=7)
        ax.set_title(f"{sc['label']}   (n = {sc['n']}, observed {sc['observed']:.0%})\n"
                     f"shown at: {sc['nearest']:.1f} m, closing {sc['closing']:+.1f} m/s, "
                     f"{sc['n5']}{'+' if sc['n5'] == 3 else ''} within 5 m", fontsize=10)
    top, bottom = axes[0, -1].get_position(), axes[1, -1].get_position()
    cax = fig.add_axes([top.x1 + 0.02, bottom.y0 + 0.1 * (top.y1 - bottom.y0), 0.015,
                        0.8 * (top.y1 - bottom.y0)])
    fig.colorbar(cf, cax=cax, label="P(lose the ball)", format=lambda v, _: f"{v:.0%}")
    fig.suptitle("Logistic GAM: P(lose the ball) by release location and tracking pressure, own half\n"
                 f"pressure measured {PRESSURE_LEAD_S:g} s before release; {len(df)} open-play "
                 f"possessions, {df['match_id'].n_unique()} matches; attacking left to right",
                 fontsize=12)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_terms(gam, df: pl.DataFrame, path):
    """P(loss) as each pressure measure varies, the others held at their medians, at
    the median release location; shaded = 95% interval; grey = where the data are."""
    ref = df.select(FEATURES).median().to_numpy()[0]
    ref[4] = round(ref[4])
    panels = [(2, np.linspace(0, CAP_M, 151), "distance to nearest opponent (m)"),
              (3, np.linspace(-4, 8, 121), "closing speed of nearest opponent (m/s)"),
              (4, np.arange(4), "opponents within 5 m (3 = 3+)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, (k, values, label) in zip(axes, panels):
        X = np.tile(ref, (len(values), 1))
        X[:, k] = values
        p, ci = gam.predict_proba(X), gam.confidence_intervals(X, width=0.95)
        data = df[FEATURES[k]].to_numpy()
        if k == 4:
            ax.errorbar(values, p, yerr=[p - ci[:, 0], ci[:, 1] - p], fmt="o", color="firebrick", capsize=4)
            counts = np.bincount(data.astype(int), minlength=4)
            ax.set_xticks(values, [f"{v}\n(n={c})" for v, c in zip(values, counts)])
        else:
            ax.plot(values, p, color="firebrick")
            ax.fill_between(values, ci[:, 0], ci[:, 1], color="firebrick", alpha=0.2, linewidth=0)
            hx = ax.twinx()
            hx.hist(data[(data >= values[0]) & (data <= values[-1])], bins=40, color="0.85", zorder=0)
            hx.set_yticks([])
            ax.set_zorder(hx.get_zorder() + 1)
            ax.patch.set_visible(False)
        ax.set_xlabel(label)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("P(lose the ball)")
    fig.suptitle(f"Pressure terms of the GAM, one at a time (others at their medians: "
                 f"{ref[2]:.1f} m, {ref[3]:+.1f} m/s, {ref[4]:.0f} within 5 m; location "
                 f"{ref[0]:.0f} m from goal, {ref[1]:.0f} m off centre)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = build()
    print(f"{len(df)} own-half possessions, loss rate {df['loss'].mean():.3f}")
    df.select("match_id", "event_id", "x_from_goal", "abs_y", "loss", "loss_reason",
              *FEATURES[2:]).write_csv(OUT_DIR / "tracking_pressure.csv")
    print(df.group_by(pl.col("nearest_m").cut([2, 4, 8])).agg(n=pl.len(), loss_rate=pl.col("loss").mean())
          .sort("nearest_m"))

    scores = cross_validate(df)
    print("leave-one-match-out CV:"); print(scores)
    scores.write_csv(OUT_DIR / "tracking_gam_cv_scores.csv")

    gam = fit(df.select(FEATURES).to_numpy(), df["loss"].to_numpy())
    gam.summary()
    plot_surfaces(gam, df, OUT_DIR / "ball_loss_tracking_gam.png")
    plot_terms(gam, df, OUT_DIR / "ball_loss_tracking_terms.png")
    print("wrote tracking_pressure.csv tracking_gam_cv_scores.csv ball_loss_tracking_gam.png "
          "ball_loss_tracking_terms.png to", OUT_DIR)


if __name__ == "__main__":
    matplotlib.use("Agg")         # only when run as a script: importers keep their backend
    main()
