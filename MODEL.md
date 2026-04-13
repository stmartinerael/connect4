# Model

This program uses a small dense neural network.

## What goes in

Each board position is turned into 3 planes:

1. the current player's pieces
2. the other player's pieces
3. whose turn it is

That gives a flat input of `3 x 6 x 7 = 126` numbers.

## What comes out

The model produces 8 values:

- 7 policy logits, one for each column
- 1 value head

The logits are turned into move probabilities with softmax. The value head is passed through `tanh`, so it stays between `-1` and `1`.

Interpretation:

- `1` means the position looks winning for the side to move
- `0` means roughly even
- `-1` means the position looks losing for the side to move

## How it learns

The program generates self-play games with MCTS.

For each position it saves:

- the encoded board state
- the search policy from MCTS
- the final game outcome

Training then teaches the model to do two things at once:

- match the search policy
- predict the final outcome

## How search uses the model

MCTS uses the model in two ways:

- the policy head gives prior probabilities for moves
- the value head estimates leaf positions without playing to the end

During self-play, root Dirichlet noise is added so the program keeps exploring.

## What autotrain does

`autotrain` repeats this loop:

1. generate self-play data
2. train a fresh candidate model
3. compare the candidate to the current best model
4. promote the candidate only if it clearly wins
5. stop after several failed promotions

It also tries different hidden sizes, learning rates, epoch counts, self-play game counts, and search simulation counts.

## Current limits

- the model is fully connected, not a convolutional or residual net
- training is simple SGD, not a large-batch optimizer
- improvement is judged by head-to-head match results, not formal statistical tests
- this is meant to be practical and inspectable, not state of the art
