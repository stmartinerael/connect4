package main

import (
	"fmt"
	"io"
)

// runPredict executes the model inspection command for one board position.
func runPredict(args []string, stdout, stderr io.Writer) error {
	fs := newFlagSet("predict", stderr, "Inspect policy/value output for a position.")
	modelPath := fs.String("model", "", "model path")
	movesArg := fs.String("moves", "", "comma-separated move list")
	quiet, verbose := addVerbosityFlags(fs)
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *modelPath == "" {
		fs.Usage()
		return fmt.Errorf("predict requires -model")
	}

	progress := NewProgress("predict", stdout, *quiet, *verbose)
	progress.Startf("starting model=%s moves=%q", *modelPath, *movesArg)

	model, err := LoadDenseModel(*modelPath)
	if err != nil {
		return err
	}
	board, err := boardFromMoves(*movesArg)
	if err != nil {
		return err
	}
	progress.Maybef("position ply=%d next=%s", board.MoveCount(), board.NextPlayer())
	output, err := predictBoard(model, board, board.NextPlayer())
	if err != nil {
		return err
	}
	io.WriteString(stdout, renderBoard(board))
	progress.Finalf("value=%.4f policy=%v", output.Value, output.Policy)
	return nil
}
