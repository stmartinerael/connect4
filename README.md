# Connect4 Training Program

This repository is a single Go program for playing Connect Four, generating self-play data, and training a small model from that data.

It can:
- play games in the terminal
- generate replay data
- train a model from saved games
- compare two controllers
- inspect what a model thinks about one position

## Quick Start

Run this:

```sh
./doit
```

That script will:
1. generate self-play data
2. train a first model
3. test that model
4. generate more data with that model
5. train a second model
6. compare the two models

All output files go in `artifacts/`.

## Common Commands

Generate self-play data:

```sh
go run . selfplay -out artifacts/selfplay.jsonl -games 20 -simulations 64
```

Train a model from replay data:

```sh
go run . train -replay artifacts/selfplay.jsonl -out artifacts/model.json -epochs 5 -hidden 64,64
```

Inspect a model on one position:

```sh
go run . predict -model artifacts/model.json -moves "3,3,2,4"
```

Compare two controllers:

```sh
go run . eval -player1 mcts -player2 random -model1 artifacts/model.json -games 50
```

Play in the terminal:

```sh
go run . play -player1 human -player2 mcts -model2 artifacts/model.json
```

Commands print progress by default. Add `-quiet` if you only want the final summary.

## Files

- Replay data is written as JSONL.
- Model checkpoints are written as JSON.
- Generated files live in `artifacts/`.

## Tests

Run the test suite with:

```sh
GOCACHE=$(pwd)/.gocache go test ./...
```
