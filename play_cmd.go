package main

import (
	"context"
	"io"
	"math/rand"
)

// runPlay executes the interactive local play command.
func runPlay(args []string, stdin io.Reader, stdout, stderr io.Writer) error {
	fs := newFlagSet("play", stderr, "Play a local terminal game.")
	playerOne := fs.String("player1", "human", "controller for player one: "+controllerHelpText)
	playerTwo := fs.String("player2", "mcts", "controller for player two: "+controllerHelpText)
	modelOne := fs.String("model1", "", "model path for player one")
	modelTwo := fs.String("model2", "", "model path for player two")
	simulations := fs.Int("simulations", 64, "MCTS simulations per move")
	seed := fs.Int64("seed", 1, "random seed")
	quiet, verbose := addVerbosityFlags(fs)
	if err := fs.Parse(args); err != nil {
		return err
	}

	progress := NewProgress("play", stdout, *quiet, *verbose)
	progress.Startf("starting player1=%s player2=%s simulations=%d seed=%d", *playerOne, *playerTwo, *simulations, *seed)

	rng := rand.New(rand.NewSource(*seed))
	searchConfig := defaultSearchConfig()
	searchConfig.EnableRootNoise = false
	one, err := buildController(*playerOne, *modelOne, *simulations, stdin, stdout, rand.New(rand.NewSource(rng.Int63())), searchConfig)
	if err != nil {
		return err
	}
	two, err := buildController(*playerTwo, *modelTwo, *simulations, stdin, stdout, rand.New(rand.NewSource(rng.Int63())), searchConfig)
	if err != nil {
		return err
	}

	board := NewBoard()
	for !board.IsTerminal() {
		progress.Maybef("ply %d next=%s", board.MoveCount()+1, board.NextPlayer())
		if !*quiet {
			io.WriteString(stdout, renderBoard(board))
		}
		controller := one
		if board.NextPlayer() == PlayerTwo {
			controller = two
		}
		column, err := selectMoveWithProgress(context.Background(), controller, board, progress, "search")
		if err != nil {
			return err
		}
		next, move, err := board.WithMove(column)
		if err != nil {
			return err
		}
		progress.Maybef("%s played column %d", move.Player, move.Column)
		board = next
	}

	io.WriteString(stdout, renderBoard(board))
	progress.Finalf("result=%s winner=%s", board.Result().Status, board.Winner())
	return nil
}
