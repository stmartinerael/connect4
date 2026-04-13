# Connect4 Training System

This repository is a self-contained Go program for Connect Four self-play, dense-model training, evaluation, prediction, and local terminal play.

## Quick Start

Generate self-play data:

```sh
go run . selfplay -out artifacts/selfplay.jsonl -games 20 -simulations 64
```

Train a model:

```sh
go run . train -replay artifacts/selfplay.jsonl -out artifacts/model.json -epochs 5 -hidden 64,64
```

Inspect a position:

```sh
go run . predict -model artifacts/model.json -moves "3,3,2,4"
```

Evaluate two controllers:

```sh
go run . eval -player1 mcts -player2 random -model1 artifacts/model.json -games 50
```

Play in the terminal:

```sh
go run . play -player1 human -player2 mcts -model2 artifacts/model.json
```

Or run the full recommended workflow:

```sh
./doit
```

## Artifacts

- Models are JSON checkpoints written by `train`.
- Replay data is JSONL, one `TrainingSample` per line.
- Generated outputs default to `artifacts/`.

## Development

```sh
gofmt -w *.go
GOCACHE=$(pwd)/.gocache go test ./...
```
