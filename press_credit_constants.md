# Constants in `notebook/press-credit-gnn.ipynb`

Every upper-case name assigned in the notebook's code cells (22), plus the settings that are
keyword arguments with defaults of the one function that uses them (the Cell column names the
function), grouped by what they are for. The "Value" of an argument is its default. **Affects results** = changing it changes P(loss), press credit or P(progression), directly
or through the positions the models see; **display** = only changes the pictures and labels;
**lookup** = a table built from the data, not a setting.

Constants of the `tracking_gnn` package are used through `common.` (`gnn_common.py`, e.g.
`common.VEL_LAG`), `pg.` (`pass_gnn.py`), `lg.` (`ball_loss_gnn.py`)
and `oop_structure.` (`oop_structure.py`, the oop-block and play-on rules); they are not listed here.

## 1. Data and match (cells 2–4)

| Constant | Cell | Value | Purpose | Kind |
|---|---|---|---|---|
| `FPS` | 2 | `common.FPS` (10) | Tracking frames per second: frames to seconds in labels, timelines and the ball-speed test | setup |
| `OPENDATA_ROOT` | environment variable (set in `.env`, see `.env.example`) | your path | The SkillCorner `opendata` checkout; `common.matches_dir()` reads it (no paths are hard-coded) | setup |
| `OPENDATA_ROOT` | 3 | first of `CANDIDATES` that exists | Root of that checkout | setup |
| `DATA_DIR` | 3 | `OPENDATA_ROOT / "data"` | Data folder | setup |
| `MATCH_ID` | 3 | `1996435` (`1925299` commented out) | The match analysed; both are pose matches, left out of the models' training | **affects results** |
| `MATCH_DIR` | 3 | `DATA_DIR / "matches" / MATCH_ID` | That match's files | setup |
| `PITCH_LENGTH`, `PITCH_WIDTH` | 4 | from `match.json` | Pitch size, for drawing | display |
| `TEAM_NAME` | 4 | `{team_id: short name}` | Team names in labels and tables | lookup |
| `TEAM_COLOR` | 4 | home red `#d62728`, away blue `#1f77b4` | Team colours in the animations | display |

## 2. Sequences and cleaning the tracking (cells 9, 10, 12)

Used by `sequence_state`, which corrects the tracked positions every model then sees.

| Constant | Cell | Value | Purpose | Kind |
|---|---|---|---|---|
| `undetected_alpha` | 12 (`draw_scene` argument) | `0.3` | Opacity of players (and an untrusted ball) whose position is SkillCorner's estimate (`is_detected = False`), so real detections stand out | display |
| `ball_far_m` | 12 (`sequence_state` argument) | `5.0` m | The ball's `is_detected` flag is unreliable: during dropouts the tracked ball becomes a phantom hovering away from everyone. A ball more than this far from every player **and** slower than `ball_slow_m` is untrustworthy | **affects results** (ball position, so which defenders count as movers) |
| `ball_slow_m` | 12 (`sequence_state` argument) | `1.0` m per frame (10 m/s) | The "barely moving" half of that test: a genuine long ball far from players is moving fast, a phantom is not | **affects results** |
| `pitch_pad_m` | 12 (`draw_scene` argument) | `8.0` m | Margin drawn around the pitch | display |
| `_PHASES_SORTED` | 9 | phases table as dicts | Phases of play in time order: which team has the ball and when a sequence ends (more reliable than the frame-level `possession` signal) | lookup |
| `_PITCH` | 9 | mplsoccer `Pitch` (SkillCorner coordinates, this pitch's size) | The pitch drawing used by every animation | display |
| `_POSSESSIONS` | 12 | `player_possession` events: start, end, player | Who is on the ball at each frame (the frame-level possession lags at transitions); nobody between possessions ("On the ball: nobody") | lookup |
| `carrier_far_m` | 12 (`sequence_state` argument) | `5.0` m | Normally the carrier is within about 1 m of the ball (90% of frames within 2.5 m). Beyond this gap one of the two tracked positions is wrong, and `sequence_state` corrects it: an off-camera carrier is moved to the ball, an untrusted ball is moved to a detected carrier, otherwise the carrier's ring is dropped as doubtful | **affects results** (corrected positions are model inputs) |
| `moved_m` | 12 (`sequence_state` argument) | `0.5` m | A correction smaller than this is not labelled "position estimated" | display |
| `ramp_frames` | 12 (`smooth_offsets` argument) | `7` frames (±0.7 s) | Corrections fade in and out over this many frames (a moving average) instead of snapping when a possession starts or ends | **affects results** (smooths corrected positions) |

## 3. Detecting the press (cells 10, 12, 14, 17, 22)

| Constant | Cell | Value | Purpose | Kind |
|---|---|---|---|---|
| `PRESS_SUBTYPES` | 10 | `["pressing", "pressure", "counter_press"]` | Which SkillCorner `on_ball_engagement` subtypes count as the opposition pressing (`recovery_press` and `other` do not). Used to count SkillCorner presses per build-up, to pick the press shown in the animation, and to mark which oop players are engaging the carrier (`engaged`) | **affects results** |
| `_ENGAGEMENTS` | 10 | `on_ball_engagement` events, as `Engagement(start, end, player_id, team_id, kind, target)` | Every defensive engagement, starting at `frame_physical_start` (when the defender starts moving at the carrier) where available | lookup |
| `_PRESS_COLOR` | 12 | `"darkorange"` | Colour of pressers' rings and lines | display |
| `press_lookback` | 17 (`spells_on_ball` argument) | `10` frames (1 s) | `baseline_frame`, the spot each oop player's credit is measured from, is this long before he gets the ball (an oop player can start pressing while the pass to him travels). Every opponent on the pitch then is a mover | **affects results** |
| `_KEEPERS` | 14 | players listed as GK in `lineup` | Goalkeeper flags in the graphs; the goalkeeper is left out of the pressing unit | **affects results** |

## 4. Models and the P(loss) animation (cell 14)

| Constant | Cell | Value | Purpose | Kind |
|---|---|---|---|---|
| `PASS_GNN` | 14 | `"pass_gnn_22.pt"` | Pass-GNN checkpoint, from `outputs/pass_gnn/` (w = P(pass to j), q = P(it fails)) | **affects results**; its node features must match `common.NODE_FEATURES` |
| `BALL_GNN` | 14 | `"ball_loss_gnn.pt"` | Ball-GNN checkpoint, from `outputs/ball_loss_gnn/` (r = P(he releases the ball), d = P(he loses it on the ball, given he keeps it)) | **affects results**; same check |
| `_RELEASE`, `_ON_BALL` | 14 | indices of `"release"` and `"on_ball"` in the ball checkpoint's targets | Which ball-GNN outputs are r and d | lookup |
| `width_per_probability` | 14 (`draw_pass_lines` argument) | `10` | A pass line's width is this times w (P(the pass goes to him)); used by both the P(loss) and the combined animation | display |
| `q_scale_max` | 14 (`animate_ball_loss_risk_gnn` argument) | `0.8` | The q colour scale in the P(loss) animation runs from 0 to this | display |
| `white_text_from` | 14 (`animate_ball_loss_risk_gnn` argument) | `0.55` | Tags on a colour darker than this (0–1 on the scale) get white text | display |
| `key_fontsize` | 14 (`animate_ball_loss_risk_gnn` argument) | `10` | Font size of the key above the pitch (top right, its right edge on the right touchline) that names the two numbers on each tag | display |
| `p_loss_fontsize` | 14 (`animate_ball_loss_risk_gnn` argument) | `30` | Font size of the P(loss) number above the pitch | display |
| `p_loss_scale_max` | 14 (`animate_ball_loss_risk_gnn` argument) | `0.6` | The P(loss) number is deepest red at this P(loss) and above | display |
| `p_loss_lightest` | 14 (`animate_ball_loss_risk_gnn` argument) | `0.45` | Colour of the P(loss) number at P(loss) 0, as a point on the red scale (0-1), so it never gets too pale to read | display |
| `width_in`, `height_in` | 12 (`new_scene_figure` arguments) | `12.0`, `7.4` | Size (inches) of the P(loss) and credit animations, sized so the pitch fills the plot | display |
| `label_room` | 12 (`new_scene_figure` argument) | `0.2` | Share of the figure height above the pitch, for the label | display |

## 5. Press credit (cell 17)

| Constant | Cell | Value | Purpose | Kind |
|---|---|---|---|---|
| `every` | 17 (`animate_presser_credit` argument) | `5` frames (0.5 s) | The animation recomputes the credit this often during a spell (`presser_credit_track`); the tables are unaffected | display (the animation's numbers) |
| `defenders_named` | 17 (`animate_presser_credit` argument) | `3` | Defenders named in the animation's label | display |
| `credit_scale_max` | 17 (`animate_presser_credit` argument) | `0.35` | The credit colour scale runs from −this to +this (35 points) | display |
| `white_text_from` | 17 (`animate_presser_credit` argument) | `0.3` | Credit tags this far from the middle of the scale (0–1) get white text | display |

## 6. P(progression) (cells 21–24)

| Constant | Cell | Value | Purpose | Kind |
|---|---|---|---|---|
| `q_scale_max` | 23 (`animate_loss_and_progression` argument) | `0.8` | The pass tags' colour scale runs from 0 to this P(the pass fails), as in the P(loss) animation | display |
| `white_text_from` | 23 (`animate_loss_and_progression` argument) | `0.55` | Pass tags on a colour darker than this (0-1 on the scale) get white text | display |
| `key_fontsize` | 23 (`animate_loss_and_progression` argument) | `10` | Font size of the key to the pass tags (top right, under the two large numbers) | display |
| `timeline_gap_steps` | 23 (`animate_loss_and_progression` argument) | `2` | The timeline's lines break where more than this many drawn frames are missing | display |
| `headline_fontsize` | 23 (`animate_loss_and_progression` argument) | `30` | Font size of the large P(loss) and P(progression) numbers above the pitch | display |
| `caption_fontsize` | 23 (`animate_loss_and_progression` argument) | `12` | Font size of their captions | display |
| `p_loss_scale_max` | 23 (`animate_loss_and_progression` argument) | `0.6` | The P(loss) number is deepest red at this value and above | display |
| `p_progression_scale_max` | 23 (`animate_loss_and_progression` argument) | `0.6` | The P(progression) number is deepest green at this value and above | display |
| `headline_lightest` | 23 (`animate_loss_and_progression` argument) | `0.45` | Each number's colour at 0, as a point on its colour scale (0-1), so it never gets too pale to read | display |
| `headline_gap_pt` | 23 (`animate_loss_and_progression` argument) | `150` | Points between the right edges of the P(loss) and P(progression) numbers | display |

## Settings worth knowing when results look odd

- **Where each oop player's credit is measured from:** `press_lookback` (the baseline: this long before
  the carrier gets the ball). Every opponent is a mover; the earlier tracking-based press detection
  (10 m / 2 m/s) and mover filters (30 m / 2 m) were removed.
- **What the models see:** `carrier_far_m`, `ball_far_m`, `ball_slow_m`, `ramp_frames` (corrected
  positions), `_KEEPERS`; velocities come from the
  package.
- **Must match the checkpoints:** `PASS_GNN`, `BALL_GNN` (cell 14 refuses a checkpoint trained on other
  node features).
- `MATCH_ID` is the only match the notebook covers.
