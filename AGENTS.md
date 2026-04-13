# Repository Guidelines

## Project Structure & Module Organization
This repository is one Go program, not a reusable library. The root package is `main`. Core board rules live in `board.go`, search in `mcts.go`, model inference in `model.go`, training in `trainer.go`, self-play in `selfplay.go`, iterative training in `autotrain.go`, replay I/O in `replay.go`, and command handling in `main.go` plus the `*_cmd.go` files. Tests live at the repo root and should check program behavior.

Keep new files in the repo root unless there is a real need for a subpackage. Prefer concrete program code over extra abstraction layers.

## Build, Test, and Development Commands
- `gofmt -w *.go`: format all Go files in the repository.
- `go test ./...`: run the full test suite.
- `GOCACHE=$(pwd)/.gocache go test ./...`: run tests with a local cache when the default cache path is not writable.
- `go run . help`: show the available commands.
- `go run . autotrain -artifacts artifacts`: run the iterative self-play, train, and evaluation loop.
- `make help`: show the most useful local automation targets.
- `make callgraph`: build a static DOT, SVG, and HTML callgraph under `artifacts/callgraph/`.
- `./doit`: run the recommended iterative training workflow.

CLI commands should print a startup line right away and regular progress during longer work. Use `-quiet` only when you want the final summary.

Do not treat `.gocache/` as source; it is generated build output.

## Coding Style & Naming Conventions
Follow the Google Go Style Guide: <https://google.github.io/styleguide/go/>. In practice for this repo:
- run `gofmt`; do not hand-format Go code
- prefer clear, direct names over clever names
- use `MixedCaps` for Go identifiers, never snake_case
- write comments in plain English
- explain why code exists when the reason is not obvious
- keep abstractions concrete unless there is a real runtime boundary

## Testing Guidelines
Use the standard `testing` package. Name tests `TestXxx` and keep them behavior-focused. Cover board legality, self-play, replay I/O, model save/load, training behavior, CLI subcommands, and failure paths that users can hit from the terminal.

## Commit & Pull Request Guidelines
Use short imperative commit messages, for example: `Add Connect4 core library and Parnas-oriented interfaces`.

Pull requests should include:
- a short summary of the user-visible change
- any command or artifact format changes
- test evidence, usually `go test ./...`
- notes about output, docs, or behavior changes when they matter
