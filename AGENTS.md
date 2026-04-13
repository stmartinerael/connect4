# Repository Guidelines

## Project Structure & Module Organization
This repository is a single Go program, not a reusable library. The root package is `main`. Core board rules live in `board.go`, search in `mcts.go`, self-play in `selfplay.go`, dense-model inference/training in `model.go` and `trainer.go`, replay storage in `replay.go`, and command handling is split across `main.go` plus command-focused `*_cmd.go` files. Tests live at the repo root and should validate program behavior, not library abstractions.

Keep new files in the repo root unless a real subpackage boundary becomes necessary. Prefer concrete program logic over reusable-library layering.

## Build, Test, and Development Commands
- `gofmt -w *.go`: format all Go files in the repository.
- `go test ./...`: run the full test suite.
- `GOCACHE=$(pwd)/.gocache go test ./...`: use a local build cache when the default cache path is not writable.
- `go run . help`: show the available commands.
- `./doit`: run the recommended self-play -> train -> eval workflow.
- CLI commands should print a startup line immediately and regular progress during long work; `-quiet` is opt-out.

Do not treat `.gocache/` as source; it is generated build output.

## Coding Style & Naming Conventions
Follow the Google Go Style Guide: <https://google.github.io/styleguide/go/>. In practice for this repo:
- always format with `gofmt`; do not hand-tune whitespace
- prefer clarity, simplicity, and maintainability over cleverness
- use `MixedCaps`/`mixedCaps`, never snake_case for Go identifiers
- write comments for rationale (`why`), not for obvious control flow (`what`)
- use plain English in comments, help text, and error messages
- keep names predictable and domain-specific (`Board`, `SearchConfig`, `DenseModel`)
- avoid unnecessary abstractions; prefer concrete structs/functions over interfaces unless there is a real runtime boundary

## Testing Guidelines
Use the standard `testing` package. Name tests `TestXxx` and keep them behavior-focused. Cover board legality, self-play generation, replay I/O, model save/load, training behavior, CLI subcommands, and operator-facing failure paths. Prefer end-to-end tests of concrete program paths over abstraction-level unit tests.

## Commit & Pull Request Guidelines
Current history uses short imperative commit messages, e.g. `Add Connect4 core library and Parnas-oriented interfaces`. Follow that style.

For pull requests, include:
- a brief summary of the behavioral change
- any command or artifact format changes
- test evidence (`go test ./...`)
- notes on architecture impact if program flow or training defaults change
