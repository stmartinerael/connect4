package main

import (
	"context"
	"io"
	"math/rand"
	"strings"
)

// runEval executes the controller-vs-controller evaluation command.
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

	rng := rand.New(rand.NewSource(*seed))
	wins := map[Player]int{}
	draws := 0
	searchConfig := defaultSearchConfig()
	searchConfig.EnableRootNoise = false
	for index := 0; index < *games; index++ {
		progress.Maybef("game %d/%d", index+1, *games)
		one, err := buildController(*playerOne, *modelOne, *simulations, strings.NewReader(""), io.Discard, rand.New(rand.NewSource(rng.Int63())), searchConfig)
		if err != nil {
			return err
		}
		two, err := buildController(*playerTwo, *modelTwo, *simulations, strings.NewReader(""), io.Discard, rand.New(rand.NewSource(rng.Int63())), searchConfig)
		if err != nil {
			return err
		}
		board, err := playGame(context.Background(), one, two)
		if err != nil {
			return err
		}
		if board.Result().Status == StatusDraw {
			draws++
		} else {
			wins[board.Winner()]++
		}
		progress.Maybef("score player1=%d player2=%d draws=%d", wins[PlayerOne], wins[PlayerTwo], draws)
	}

	progress.Finalf("games=%d player1=%d player2=%d draws=%d", *games, wins[PlayerOne], wins[PlayerTwo], draws)
	return nil
}
