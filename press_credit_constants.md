# Constants in `notebook/press-credit-gnn.ipynb`

Every upper-case name assigned in the notebook's code cells (43 in all), grouped by what it
is for. **Affects results** = changing it changes P(loss), press credit or P(beat), directly
or through the positions the models see; **display** = only changes the pictures and labels;
**lookup** = a table built from the data, not a setting.

Constants from the scripts are used through `common.` (`gnn_common.py`, e.g. `common.FPS`,
`common.VEL_LAG`), `pg.` (`pass_gnn.py`) and `pb.` (`press_beat.py`); they are not listed here.

## 1. Data and match (cells 3–4)

| Constant | Cell | Value | Purpose | Kind |
|---|---|---|---|---|
| `CANDIDATES` | 3 | three paths | Places to look for the SkillCorner `opendata` checkout | setup |
| `OPENDATA_ROOT` | 3 | first of `CANDIDATES` that exists | Root of that checkout | setup |
| `DATA_DIR` | 3 | `OPENDATA_ROOT / "data"` | Data folder | setup |
| `MATCH_ID` | 3 | `1925299` | The match analysed (out of sample for every model: the pose matches are left out of training) | **affects results** |
| `MATCH_DIR` | 3 | `DATA_DIR / "matches" / MATCH_ID` | That match's files | setup |
| `PITCH_LENGTH`, `PITCH_WIDTH` | 4 | from `match.json` | Pitch size, for drawing | display |
| `TEAM_NAME` | 4 | `{team_id: short name}` | Team names in labels and tables | lookup |
| `TEAM_COLOR` | 4 | home red `#d62728`, away blue `#1f77b4` | Team colours in the animations | display |
| `_PITCH` | 9 | mplsoccer `Pitch` (SkillCorner coordinates, this pitch's size) | The pitch drawing used by every animation | display |

## 2. Cleaning the tracking: who has the ball, where it really is (cells 9, 12)

Used by `sequence_state`, which corrects the tracked positions every model then sees.

| Constant | Cell | Value | Purpose | Kind |
|---|---|---|---|---|
| `UNDETECTED_ALPHA` | 9 | `0.3` | Opacity of players (and an untrusted ball) whose position is SkillCorner's estimate (`is_detected = False`), so real detections stand out | display |
| `BALL_FAR_M` | 9 | `5.0` m | The ball's `is_detected` flag is unreliable: during dropouts the tracked ball becomes a phantom hovering away from everyone. A ball more than this far from every player **and** slower than `BALL_SLOW_M` is treated as untrustworthy | **affects results** (ball position, so which defenders count as movers) |
| `BALL_SLOW_M` | 9 | `1.0` m per frame (= 10 m/s at 10 fps) | The "barely moving" half of that test: a genuine long ball far from players is moving fast, a phantom is not | **affects results** |
| `_PHASES_SORTED` | 9 | phases table as dicts | Phases of play in time order, used to decide which team has the ball and when a sequence ends (more reliable than the frame-level `possession` signal) | lookup |
| `_TRACKING_FPS` | 12 | `10` | Tracking frame rate (same value as `common.FPS`) | setup |
| `_POS` | 12 | `{player_id: position}` | Each player's position in the match sheet (GK, CF, …) | lookup |
| `_CARRIERS` | 12 | player_possession intervals | Who is on the ball at each frame, from the events (the frame-level possession lags at transitions) | lookup |
| `CARRIER_FAR_M` | 12 | `5.0` m | Normally the carrier is within about 1 m of the ball (90% of frames within 2.5 m). Beyond this gap one of the two tracked positions is wrong, and `sequence_state` corrects it: an off-camera carrier is moved to the ball, an untrusted ball is moved to a detected carrier, otherwise the carrier's ring is dropped as doubtful | **affects results** (corrected positions are model inputs) |
| `_MOVED_M` | 12 | `0.5` m | A correction smaller than this is not labelled "position estimated" | display |
| `_RAMP_FRAMES` | 12 | `7` frames (±0.7 s) | Corrections are faded in and out over this many frames (a moving average) instead of snapping when a possession starts or ends | **affects results** (smooths corrected positions) |
| `_POSSESSION_ENDS` | 12 | possessions with end type and `high_pass` | How each possession ended, to describe what the ball is doing between possessions | lookup (display) |
| `_POSSESSION_STARTS` | 12 | start frames of the above | Index into `_POSSESSION_ENDS` | lookup |
| `_BALL_Z` | 12 | `{frame: ball height}` | Ball height, to tell lofted from ground passes when `high_pass` is missing | lookup (display) |
| `LOFTED_Z_M` | 12 | `1.5` m | A pass whose ball peaks above this is "lofted" in the label (all 53 flagged high passes in this match peak above it; 98% of flagged ground passes stay below) | display |
| `_END_LABEL` | 12 | `{clearance: "Clearance", shot: "Shot", possession_loss: "Loose ball"}` | Label text for the ball between possessions | display |

## 3. Detecting the press (cells 10, 12, 14, 17)

| Constant | Cell | Value | Purpose | Kind |
|---|---|---|---|---|
| `PRESS_SUBTYPES` | 10 | `["pressing", "pressure", "counter_press"]` | Which SkillCorner `on_ball_engagement` subtypes count as the opposition pressing (`recovery_press` and `other` do not). Used to count SkillCorner presses per build-up, to pick the press shown in the animation, and to set `press_start`, the baseline the press credit is measured from | **affects results** |
| `_ENGAGEMENTS` | 12 | on_ball_engagement events | Every defensive engagement, starting at `frame_physical_start` (when the defender starts moving at the carrier) where available | lookup |
| `_PRESS_COLOR` | 12 | `"darkorange"` | Colour of pressers' rings and lines | display |
| `PRESS_RADIUS_M` | 17 | `10.0` m | Tracking-based press detection: an opponent within this distance of the carrier ... | **affects results** (`press_start`) |
| `PRESS_CLOSING_MS` | 17 | `2.0` m/s | ... closing on him at least this fast (over 0.4 s) counts as a press, even without a SkillCorner label | **affects results** |
| `PRESS_LOOKBACK` | 17 | `10` frames (1 s) | That rule is also checked this long before he gets the ball (a defender can start pressing while the pass to him travels) | **affects results** |
| `CARRIER_POCKET` | 14 | `True` | In `press_beaten`: a carrier standing in a free pocket inside the pressing unit's hull counts as already past the press. Frames where the press is beaten are skipped for both P(loss) and P(beat) | **affects results** |

## 4. Models (cell 14)

| Constant | Cell | Value | Purpose | Kind |
|---|---|---|---|---|
| `PASS_GNN` | 14 | `"pass_gnn_22.pt"` | Which pass-GNN checkpoint to load from `outputs/pass_gnn/` | **affects results** |
| `_PASS_SCALE` | 14 | `30.0` for `pass_gnn.pt`, else `1.0` | Puts the graph back on the pass model's training scale: `dist_passer` and the edge distances divided by this (`pass_gnn.pt` was trained with distances / 30; later checkpoints in metres) | **affects results**; must match the checkpoint |
| `_LOSS_SCALE` | 14 | `1.0` | Same for the ball-loss model's `dist_passer` (`30.0` only for the old ball-loss checkpoint) | **affects results**; must match the checkpoint |
| `_DIST` | 14 | index of `dist_passer` | Which node-feature column the two scales apply to | lookup |
| `_ON_BALL` | 14 | index of `"on_ball"` in the checkpoint's targets | Which output of the ball-loss model is p_on_ball | lookup |
| `_SHORT_NAME` | 14 | `{player_id: short name}` | Names in tables and labels | lookup |
| `_KEEPERS` | 14 | players listed as GK | Goalkeeper flags in the graphs; the goalkeeper is left out of the pressing unit | **affects results** |
| `_VEL_LAG` | 14 | `common.VEL_LAG` (4 frames, 0.4 s) | Velocities are the change in position over this many frames, as in the models' training data | **affects results**; must match training |

Note: the comment above `PASS_GNN` (on which checkpoint was trained on which scale) predates
the later retraining and is out of date.

## 5. Press credit (cell 17)

| Constant | Cell | Value | Purpose | Kind |
|---|---|---|---|---|
| `MOVER_RADIUS_M` | 17 | `30.0` m | Only opponents within this distance of the ball at the scored frame are considered as movers (get a credit) | **affects results** |
| `MOVER_MIN_M` | 17 | `2.0` m | ... and only if they moved at least this far since the baseline (the press start, or when the carrier got the ball). Also the threshold for showing a mover in the animation | **affects results** |

## 6. P(beating the press) (cell 22)

| Constant | Cell | Value | Purpose | Kind |
|---|---|---|---|---|
| `TWO_PASS_MAX_M` | 22 | `30.0` m | Two-pass routes to a teammate past the press count only up to this much total ball travel: longer ones take long enough for the press to shift, and including them inflated P(beat) without ranking the outcomes any better on held-out matches | **affects results** (P(beat) only) |

## Settings worth knowing when results look odd

- **Which frames and defenders get credit:** `PRESS_SUBTYPES`, `PRESS_RADIUS_M`, `PRESS_CLOSING_MS`,
  `PRESS_LOOKBACK` (when the press starts, i.e. the baseline), `MOVER_RADIUS_M`, `MOVER_MIN_M` (who is a
  mover), `CARRIER_POCKET` (which frames are skipped).
- **What the models see:** `CARRIER_FAR_M`, `BALL_FAR_M`, `BALL_SLOW_M`, `_RAMP_FRAMES` (corrected
  positions), `_VEL_LAG` (velocities), `_KEEPERS`.
- **Must match the checkpoints:** `PASS_GNN`, `_PASS_SCALE`, `_LOSS_SCALE`, `_VEL_LAG`.
- `_TRACKING_FPS` repeats `common.FPS` (both 10); `MATCH_ID` is the only match the notebook covers.
