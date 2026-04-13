# Connect4

`connect4` is a Go library plus a small CLI for self-play, dense-model training, evaluation, and local two-player play.

## Quick Start

Run self-play and write replay samples:

```sh
go run ./cmd/connect4 selfplay -out artifacts/selfplay.jsonl -games 20 -simulations 64
```

Train a dense JSON model from replay samples:

```sh
go run ./cmd/connect4 train -replay artifacts/selfplay.jsonl -out artifacts/model.json -epochs 5 -hidden 64
```

Inspect a position:

```sh
go run ./cmd/connect4 predict -model artifacts/model.json -moves "3,3,2,4"
```

Evaluate two agents:

```sh
go run ./cmd/connect4 eval -player1 mcts -player2 random -model1 artifacts/model.json -games 50
```

Play locally in the terminal:

```sh
go run ./cmd/connect4 play -player1 human -player2 mcts -model2 artifacts/model.json
```

## Artifact Formats

- Dense models are stored as JSON and loaded by `DensePolicyEvaluator`.
- Replay data is stored as newline-delimited JSON, one `TrainingSample` per line.

## Development

```sh
gofmt -w *.go cmd/connect4/*.go
GOCACHE=$(pwd)/.gocache go test ./...
```

The core package stays UI-free. Terminal rendering and stdin-based play live only in `cmd/connect4`.
