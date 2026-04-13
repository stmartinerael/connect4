package main

import (
	"context"
	"io"
	"math/rand"
)

// runSelfPlay executes the replay-generation command.
func runSelfPlay(args []string, stdout, stderr io.Writer) error {
	fs := newFlagSet("selfplay", stderr, "Generate replay samples by self-play.")
	output := fs.String("out", defaultReplayFile, "output replay path")
	games := fs.Int("games", 10, "number of self-play games")
	modelPath := fs.String("model", "", "optional model path")
	simulations := fs.Int("simulations", 128, "MCTS simulations per move")
	rootNoise := fs.Bool("root-noise", true, "enable root Dirichlet noise during self-play")
	seed := fs.Int64("seed", 1, "random seed")
	quiet, verbose := addVerbosityFlags(fs)
	if err := fs.Parse(args); err != nil {
		return err
	}

	progress := NewProgress("selfplay", stdout, *quiet, *verbose)
	progress.Startf("starting games=%d simulations=%d seed=%d out=%s root_noise=%t", *games, *simulations, *seed, *output, *rootNoise)

	model, err := loadModelIfPresent(*modelPath)
	if err != nil {
		return err
	}
	config := defaultSelfPlayConfig()
	config.Games = *games
	config.Search.Simulations = *simulations
	config.Search.EnableRootNoise = *rootNoise
	config.Search.Random = rand.New(rand.NewSource(*seed))
	config.Progress = progress

	samples, err := generateSelfPlay(context.Background(), model, config)
	if err != nil {
		return err
	}
	if err := ensureArtifactDir(*output); err != nil {
		return err
	}
	if err := WriteTrainingSamplesFile(*output, samples); err != nil {
		return err
	}
	progress.Finalf("wrote_samples=%d out=%s", len(samples), *output)
	return nil
}
