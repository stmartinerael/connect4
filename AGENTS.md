# Repository Guidelines

## Project Structure & Module Organization
This repository is a small Go library in a single package, `connect4`. Core game state lives in `board.go`, orchestration in `game.go`, read-only state abstraction in `position.go`, and ML-facing helpers in `ml.go`. Shared domain types are in `types.go`, package errors in `errors.go`, and package docs in `doc.go`. Tests currently live in `board_test.go`.

Keep new files in the repo root unless a real subpackage boundary appears. Prefer adding behavior to the existing module that owns that decision:
- `board.go`: legal moves, transitions, win/draw logic
- `game.go`: agent sequencing and match flow
- `ml.go`: encoders, reward logic, training helpers

## Build, Test, and Development Commands
- `gofmt -w *.go`: format all Go files in the repository.
- `go test ./...`: run the full test suite.
- `GOCACHE=$(pwd)/.gocache go test ./...`: use a local build cache when the default cache path is not writable.
- `go test -run TestPolicyAgentChoosesBestLegalMove`: run a single focused test during iteration.

Do not treat `.gocache/` as source; it is generated build output.

## Coding Style & Naming Conventions
Follow the Google Go Style Guide: <https://google.github.io/styleguide/go/>. In practice for this repo:
- always format with `gofmt`; do not hand-tune whitespace
- prefer clarity, simplicity, and maintainability over cleverness
- use `MixedCaps`/`mixedCaps`, never snake_case for Go identifiers
- write comments for rationale (`why`), not for obvious control flow (`what`)
- keep names predictable and domain-specific (`Board`, `PositionView`, `PolicyAgent`)
- avoid unnecessary abstractions; add interfaces only when they hide a real design boundary

Design changes should follow the current Parnas-style split:
- core state should not depend on ML code
- ML code may depend on read-only game-state interfaces
- prefer narrow interfaces over exposing concrete `Board` broadly

## Testing Guidelines
Use the standard `testing` package. Name tests `TestXxx` and keep them behavior-focused. Cover move legality, turn order, terminal detection, and interface-boundary behavior. When testing ML-facing code, prefer fake `PositionView` implementations instead of depending on a real `Board` unless state transitions are the point of the test.

## Commit & Pull Request Guidelines
Current history uses short imperative commit messages, e.g. `Add Connect4 core library and Parnas-oriented interfaces`. Follow that style.

For pull requests, include:
- a brief summary of the behavioral change
- any API changes or new exported types
- test evidence (`go test ./...`)
- notes on architecture impact if the `uses` relation changes
