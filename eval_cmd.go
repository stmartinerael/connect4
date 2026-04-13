package main

import (
	"context"
	"io"
)

// runEval runs the controller-vs-controller evaluation command.
func runEval(args []string, stdout, stderr io.Writer) error {
	fs := newFlagSet("eval", stderr, "Evaluate two controllers against each other.")
	playerOne := fs.String("player1", "mcts", "controller for player one: "+controllerHelpText)
	playerTwo := fs.String("player2", "random", "controller for player two: "+controllerHelpText)
	modelOne := fs.String("model1", "", "model path for player one")
	modelTwo := fs.String("model2", "", "model path for player two")
	games := fs.Int("games", 20, "number of evaluation games")
	simulations := fs.Int("simulations", 64, "MCTS simulations per move")
	seed := fs.Int64("seed", 1, "random seed")
	quiet, verbose := addVerbosityFlags(fs)
	if err := fs.Parse(args); err != nil {
		return err
	}

	progress := NewProgress("eval", stdout, *quiet, *verbose)
	progress.Startf("starting games=%d player1=%s player2=%s simulations=%d seed=%d", *games, *playerOne, *playerTwo, *simulations, *seed)
	searchConfig := defaultSearchConfig()
	searchConfig.EnableRootNoise = false
	player1Model, err := loadModelIfPresent(*modelOne)
	if err != nil {
		return err
	}
	player2Model, err := loadModelIfPresent(*modelTwo)
	if err != nil {
		return err
	}
	searchConfig.Simulations = *simulations
	summary, err := evaluateMatchup(context.Background(), EvalConfig{
		Player1Kind:  *playerOne,
		Player2Kind:  *playerTwo,
		Player1Model: player1Model,
		Player2Model: player2Model,
		Games:        *games,
		Search:       searchConfig,
		Seed:         *seed,
		Progress:     progress,
	})
	if err != nil {
		return err
	}

	progress.Finalf(
		"games=%d player1=%d player2=%d draws=%d score_rate=%.3f non_draw_win_rate=%.3f",
		summary.Games,
		summary.Player1Wins,
		summary.Player2Wins,
		summary.Draws,
		summary.ScoreRate,
		summary.NonDrawRate,
	)
	return nil
}
