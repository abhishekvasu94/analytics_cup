# Pass-option features: reference

The option features are hand-engineered numbers that `gnn_common.features()` computes for a
possible pass from the player on the ball (the **passer**, P) to each of his teammates (the
**receiver**, j). They are fed to the pass GNN's prediction head (and, in `ball_loss_gnn.py`,
added to each teammate's node), alongside what the graph already gives the network: every
player's position, velocity, team / passer / goalkeeper flags and distance to the passer.

Conventions:

- Coordinates in metres, flipped so the team on the ball attacks towards +x; the pitch runs
  from x = −52.5 (own goal line) to +52.5, halfway at x = 0.
- "Opponents" are the opponents among the graph's players (the 22 nearest to the passer).
- Constants: `CAP_M = 15` m (cap on distance features), `LANE_TRIM_M = 2` m,
  `LANE_CLOSE_M = 2` m, `LANE_OPEN_M = 5` m.
- **The lane** of a pass is the straight line P → j with `LANE_TRIM_M` (2 m) cut off each end
  (`_lane()`), so a defender pressing the passer or marking the receiver does not count as
  being in the lane; for a pass of 4 m or less, the lane is just its midpoint.

## The 13 features

| # | Feature | Definition | What it captures | Note |
|---|---|---|---|---|
| 1 | `dist_m` | Length of the pass, \|j − P\| | Short vs long pass | Identical to j's `dist_passer` node feature |
| 2 | `forward_m` | j's x − P's x | Progress: positive forward, negative backward | Derivable from the node x's |
| 3 | `open_m` | Distance from j to his nearest opponent, capped at 15 m | How free the receiver is | Capped: anything beyond 15 m counts as "free" |
| 4 | `n_within_5` | Opponents within 5 m of j, capped at 3 | How crowded the receiver is | |
| 5 | `goalkeeper` | 1 if j is the goalkeeper | Back pass to the keeper | Identical to the node goalkeeper flag |
| 6 | `recv_x` | j's x + 52.5 | How far upfield the receiver is (0 at his own goal line) | Same as the node x, rescaled |
| 7 | `recv_abs_y` | \|j's y\| | How wide the receiver is | Same as the node y without the sign |
| 8 | `forward_deep` | `forward_m` × depth of P, depth = min(max(−P's x / 52.5, 0), 1) (1 at his own goal line, 0 at halfway and beyond) | A forward pass played from deep in the own half: the long ball from the back | Interaction of 2 with P's position |
| 9 | `lane_m` | Distance from the nearest opponent to the lane, capped at 15 m | Interception risk: how clear the passing lane is | Involves three players (P, j, the opponent): the hardest for attention to work out itself |
| 10 | `lane_n` | Opponents within 2 m of the lane | How many players could cut the pass out | |
| 11 | `forward_open` | max(`forward_m`, 0) × min(`lane_m`, 5) / 5 | A forward pass that is actually on: full value when the lane is 5 m+ clear, 0 when an opponent is on the line; 0 for backward passes | Interaction of 2 and 9 |
| 12 | `passer_open_m` | Distance from P to his nearest opponent, capped at 15 m | Pressure on the passer | The same for every option in a frame: shifts the risk of every pass, does not help choose between receivers |
| 13 | `passer_n_within_5` | Opponents within 5 m of P, capped at 3 | Crowding around the passer | Same as 12 |

Grouped:

- **Duplicates of node features:** `dist_m`, `goalkeeper`, `recv_x`, `recv_abs_y`
- **Receiver openness:** `open_m`, `n_within_5`
- **Passing lane:** `lane_m`, `lane_n`
- **Pressure on the passer:** `passer_open_m`, `passer_n_within_5`
- **Progress and interactions:** `forward_m`, `forward_deep`, `forward_open`

`press_beat.onward()` uses the same lane / openness idea (a pass is playable when no opponent is
within 3 m of the lane or the receiver), but through its own `_open_pass()`, not these features.

## The feature sets tested

| Set | # | Features | Idea |
|---|---|---|---|
| **Full** | 13 | All of the above | Current code |
| **B** | 6 | `open_m`, `n_within_5`, `lane_m`, `lane_n`, `passer_open_m`, `forward_m` | Drop duplicates, `passer_n_within_5` and the interactions |
| **C** | 3 | `open_m`, `lane_m`, `passer_open_m` | Only the capped local distances |
| **D** | 6 | `dist_m`, `forward_m`, `recv_x`, `open_m`, `lane_m`, `passer_open_m` | C plus the "long pass upfield" signals |

Also run for comparison: **no option features** at all (graph only). Set A (drop only the four
duplicates, 9 features) was proposed but not run.

## Results so far (pass model)

Same 12,933 passes, 6 folds of whole matches and seed (0) for every set; press credit over all
58 build-ups of match 1925299, compared with the full set; choice weight measured on the same
1,338 carrier frames.

| | Full | B | C | D | No features |
|---|---|---|---|---|---|
| Choice log loss (held out, lower is better) | **1.272** | 1.288 | 1.277 | 1.284 | 1.285 |
| Right receiver ranked first | 53.9% | 54.0% | 53.7% | **54.3%** | 53.3% |
| Outcome AUC (held out) | **0.873** | 0.869 | 0.867 | 0.867 | 0.872 |
| Mean pass risk Σ w·q on carrier frames | **24.6%** | 30.8% | 30.5% | 29.0% | 28.6% * |
| Choice weight on CF / LW / RW | **28.0%** | 33.4% | 34.5% | 32.5% | |
| Prediction entropy (lower = sharper) | **1.27** | 1.43 | 1.44 | 1.34 | |
| Epochs before early stopping (final model) | 58 | 33 | 33 | 40 | |
| Credit correlation with full | 1 | 0.84 | 0.82 | 0.82 | 0.78 * |
| Credits 10+ points off full (of 874) | 0 | 34 | 37 | **28** | 44 * |
| Build-up 13: Ostler / Bugarija credit (pts) | −1.6 / +6.5 | −2.2 / +16.1 | −1.1 / +13.5 | −1.7 / +12.9 | +2.5 / +24.9 |

\* from an earlier run with the no-feature ball-loss model (which barely affects this credit).

What it shows so far:

- Every reduced set keeps Ostler's credit negative: the capped local measures (`open_m`, `lane_m`)
  are what fix that case.
- Every reduced set puts more choice weight on the forward line (+4.6 to +6.5 points vs the full
  set, 95% intervals from resampling build-ups all above zero) and so rates passes riskier; the
  risk of each option (q) is the same in all of them.
- This tracks how sharp each model is (entropy) and how long it trained before early stopping
  (58 epochs for the full set, 33–40 for the others), more than which features it has. Early
  stopping is judged on only 2 held-out matches, so where it stops is noisy.
- **Open question:** whether the full set is genuinely better or its one training run just
  stopped later. To settle it: train set D for a fixed 58 epochs, and the full set with two
  other seeds.
