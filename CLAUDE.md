# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Is

A single Go program (`package main`) for playing Connect Four, generating MCTS self-play data, training a small dense neural network, and running iterative training rounds with promotion/stopping rules. Not a library.

## Build and Test

```sh
make test          # run full test suite (uses local .gocache)
make fmt           # format all Go files
make vet           # run go vet
make coverage      # write cover.out and print function coverage
```

Run a single test:
```sh
GOCACHE=$(pwd)/.gocache go test -run TestXxx ./...
```

Run the full iterative training workflow:
```sh
./doit
```

Show CLI subcommands: `go run . help`

## Architecture

Everything lives in the root package. The pipeline flows:

**Board** (`board.go`, `types.go`) &rarr; **MCTS search** (`mcts.go`) &rarr; **Self-play** (`selfplay.go`) &rarr; **Training** (`trainer.go`) &rarr; **Evaluation** (`match.go`) &rarr; **Iterative loop** (`autotrain.go`)

Key components:

- `board.go` / `types.go`: Board state, move application, win detection. Board is a value type (6x7 grid + heights array).
- `model.go`: Dense neural network — 3-plane board encoding (126 floats) &rarr; hidden layers &rarr; 7 policy logits + 1 value head. Checkpoints are JSON files.
- `mcts.go`: Monte Carlo tree search with PUCT selection, optional root Dirichlet noise. The `searchPosition` function is the entry point.
- `selfplay.go`: Generates `TrainingSample` records by playing MCTS vs itself. Outcomes are labeled after each game finishes.
- `trainer.go`: SGD training with cross-entropy policy loss + squared value loss. Manual backprop through dense layers.
- `autotrain.go`: Iterative loop — generate data, train candidate, evaluate vs best model, promote if win rate exceeds threshold. Includes hyperparameter search (random then evolve).
- `match.go`: Head-to-head controller evaluation (`evaluateMatchup`).
- `practical.go`: `Controller` type dispatches moves for human/random/model/mcts player kinds.
- `replay.go`: JSONL read/write for training samples.
- `cli_common.go`: Shared CLI helpers, flag parsing, board rendering.
- `*_cmd.go`: One file per CLI subcommand (play, selfplay, train, eval, predict, autotrain).
- `progress.go`: Rate-limited progress output to stderr.
- `tools/callgraph/`: Separate tool that generates DOT/SVG/HTML callgraph visualizations.

## Artifacts

All generated files go in `artifacts/` (models, replay data, run history). This directory is gitignored. `.gocache/` is build output, not source.

## Conventions

- Follow the [Google Go Style Guide](https://google.github.io/styleguide/go/). Run `gofmt`; use `MixedCaps`, never snake_case.
- Keep new files in the repo root unless there is a real need for a subpackage.
- Tests use the standard `testing` package with `TestXxx` naming. Cover board legality, self-play, replay I/O, model save/load, training behavior, CLI subcommands, and user-facing failure paths.
- Commit messages: short imperative style (e.g., "Add iterative autotrain workflow").
- CLI commands should print a startup line immediately and regular progress during longer work. Use `-quiet` for final summary only.
