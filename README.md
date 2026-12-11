# Quantifying the effectiveness of an Out-of-Possession Structure during Opposition build-up

Modern football has evolved to the point where teams are trying to build out from the back, and the opposition are set up in such a way as to make this as difficult as possible. The goal of this project is to quantify at each moment of player possession the strengths and weaknesses of the out-of-possession (OOP) structure.

## Thesis

There are two possible goals for an effective OOP structure during opposition build-up:

1. Press high to disrupt build-up. The goal for each player in the pressing unit is to increase the probability of a turnover by any of these methods

    - Dispossessing the opponent
    - Pressuring the opponent to make a difficult pass
    - Pressuring the opponent to play a hopeful long ball
    - Forcing the ball out of bounds

2. Stay compact to limit opportunities for central progression.

Using these principles, for every frame of player possession in build-up, we calculate the probability of ball loss P(loss), and the probability of ball progression P(progression).

## Methodology

To calculate our two scores, we train two attention-based Graph Neural Networks.

### 1. Ball loss and release predictor

For every frame of player possession, this network makes two predictions:

- P(dispossessed): The probability that the player in possession is dispossessed in the next WINDOW_S(=1.0) seconds. A dispossession can include situations where the ball goes out of bounds or it is cleared. We have made the decision to include cases where the in-possession team earned a throw-in / goal-kick as a dispossession because the build-up can be said to be disrupted.
- P(release): The probability that the player in possession releases the ball in the next WINDOW_S(=1.0) seconds.

At training time, every WINDOW_S(=1.0) second window of player possession is considered. A graph is constructed with the players of both teams as nodes, and every player node connected to every other player node. Node features include the position and velocity of each player, distance from the player in possession and booleans to indicate whether they are the player in possession / teammate of the player in possession / goalkeeper.


### 2. Pass predictor

For every frame of player possession, this network predicts the likelihood of choosing each of the passing options, along with their pass failure probabilities. A pass is considered a failure if the team fails to maintain possession within RECEIVER_WINDOW_S(=1.5) seconds of receiving the ball.

At training time, all passing actions in the training data are gathered. The frame 0.5s before the pass being played is selected to construct the graph. The node features are the same as the ones in the previous network. 


### Final scores

With these, we can calculate our scores as:

```
P(loss) = (1 − P(release)) × P(dispossessed) + P(release) × Σ_j P(pass to j) × P(pass to j fails)

P(progression) = Σ_(targets j) P(pass to j) × (1 − P(pass to j fails))
```

To identify the targets to calculate P(progression), a convex hull is drawn around the OOP structure. A player is a target if he is positioned inside the OOP hull INSIDE_BEYOND_M(=2.0) meters ahead of the most advanced OOP player, or is outside the hull OUTSIDE_BEYOND_M(=10.0) meters ahead of the most advanced OOP player. In addition to this, the target must be ahead of the ball possessor.

An illustration of P(loss) and P(progression) as a build-up sequence evolves is shown below:

![P(loss) and P(progression)](./viz/p_combined_prog_and_loss.gif)


### Extension to Press Credit

The P(loss) score allows us to also understand pressing dynamics and assign an individual press credit score when the OOP team presses. For each spell of an in-possession player's possession, we calculate P(loss) normally. Now, for each OOP player, we imagine a hypothetical scenario where they stay stationary at the point they were 1 second before the in-possession player received the ball. The difference between the real P(loss) and the hypothetical P(loss) is defined to be each OOP player's press credit. If a player's press credit is positive, then that means their movement contributed positively to disrupting build-up.

An illustration of the press credit for the same build-up sequence is shown below:

![Press Credit](./viz/ploss_counterfactual.gif)


### Future Work

In this work, we use the same pass predictor network in both the P(loss) and P(progression) calculations. The intention here is to not overcomplicate the project. However, we believe that training a separate pass predictor network that takes into consideration each passing option's ball progression potential will lead to better results.


## How to run the code

1. Make sure Python3 and pip are installed

This repo was tested and developed using Python 3.11

2. Install the package in editable mode

`pip install -e .`

For the next couple of steps, if you have the SkillCorner opendata repo downloaded and would like the execution to be faster, set the environment variable `OPENDATA_ROOT` to point to the root of the repo

3. [Optional] If you want to train the models, run

```
# Train the ball loss and release model
python bin/train_ball_loss_gnn.py

# Train the pass recipient and failure predictor model
python bin/train_pass_gnn.py
```

4. Run the notebook in the notebook folder
