# Connect4 Training Program

This repository is a single Go program for playing Connect Four, generating self-play data, training a small model, and running repeated training rounds until progress stalls.

It can:
- play games in the terminal
- generate replay data
- train a model from saved games
- run iterative training rounds with promotion and stopping rules
- compare two controllers
- inspect what a model thinks about one position

## Quick Start

Run this:

```sh
./doit
```

That script runs the `autotrain` command with practical defaults. It will keep generating data, training candidates, and comparing them to the current best model until it stops seeing enough improvement.

All output files go in `artifacts/`.

## Common Commands

Show the helper targets:

```sh
make help
```

Generate self-play data:

```sh
go run . selfplay -out artifacts/selfplay.jsonl -games 20 -simulations 64
```

Train a model from replay data:

```sh
go run . train -replay artifacts/selfplay.jsonl -out artifacts/model.json -epochs 5 -hidden 64,64
```

Run the full iterative training loop:

```sh
go run . autotrain -artifacts artifacts -rounds 10 -max-failed-promotions 3
```

Generate a static callgraph you can open in a browser:

```sh
make callgraph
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
- Iterative training runs live in `artifacts/runs/`.
- `artifacts/best.json` points to the current champion.
- `artifacts/latest.json` points to the newest run.

## Model Notes

See [MODEL.md](MODEL.md) for a plain-English description of the board encoding, network output, training targets, and the `autotrain` loop.

## Tests

Run the test suite with:

```sh
GOCACHE=$(pwd)/.gocache go test ./...
```

Or use the helper targets:

```sh
make test
make vet
make coverage
```
