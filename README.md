# Connect4 Training Program

This repo is a Go program for training and testing a Connect Four bot.

It can:
- play games against itself
- save training data
- train a model
- compare two bots
- let you play in the terminal

## Easiest Way

Run this:

```sh
./doit
```

That will:
1. make self-play game data
2. train a first model
3. test that model
4. make more game data with that model
5. train a second model
6. compare the two models

Files will be written to `artifacts/`.

## Main Commands

Make self-play data:

```sh
go run . selfplay -out artifacts/selfplay.jsonl -games 20 -simulations 64
```

Commands print progress by default. Add `-quiet` if you only want the final summary.
If a flag value is wrong, the program now fails with a direct error instead of guessing.

Train a model from saved game data:

```sh
go run . train -replay artifacts/selfplay.jsonl -out artifacts/model.json -epochs 5 -hidden 64,64
```

The training command prints loss numbers for each epoch so you can see whether the model is improving.

Show what a model thinks about a position:

```sh
go run . predict -model artifacts/model.json -moves "3,3,2,4"
```

Compare two bots:

```sh
go run . eval -player1 mcts -player2 random -model1 artifacts/model.json -games 50
```

Play in the terminal:

```sh
go run . play -player1 human -player2 mcts -model2 artifacts/model.json
```

## Files

- models are saved as JSON files
- training data is saved as JSONL
- output files go in `artifacts/`

## Testing

```sh
GOCACHE=$(pwd)/.gocache go test ./...
```
