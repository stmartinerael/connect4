package main

import (
	"context"
	"io"
)

// runAutoTrainCommand runs the iterative self-play, train, and promote loop.
func runAutoTrainCommand(args []string, stdout, stderr io.Writer) error {
	fs := newFlagSet("autotrain", stderr, "Run repeated self-play, training, evaluation, and promotion rounds.")
	artifacts := fs.String("artifacts", artifactDir, "artifact root directory")
	rounds := fs.Int("rounds", 10, "maximum training rounds")
	maxFailed := fs.Int("max-failed-promotions", 3, "stop after this many failed promotions in a row")
	evalGames := fs.Int("eval-games", 40, "games per candidate-vs-best evaluation")
	baselineGames := fs.Int("baseline-games", 20, "games per candidate-vs-random baseline evaluation")
	warmup := fs.Int("warmup-rounds", 5, "random-search rounds before evolution starts")
	topK := fs.Int("top-k", 3, "number of top configs to mutate during evolution")
	searchMode := fs.String("search-mode", defaultSearchMode, "config search mode: random|evolve|random_then_evolve")
	evalSimulations := fs.Int("eval-simulations", 128, "MCTS simulations during evaluation matches")
	gamesPerRound := fs.Int("games-per-round", 200, "default self-play games per round")
	simulations := fs.Int("simulations", 128, "default self-play MCTS simulations per move")
	epochs := fs.Int("epochs", 5, "default training epochs per round")
	learningRate := fs.Float64("lr", 0.02, "default learning rate per round")
	hidden := fs.String("hidden", "64,64", "default comma-separated hidden sizes")
	seed := fs.Int64("seed", 1, "random seed")
	quiet, verbose := addVerbosityFlags(fs)
	if err := fs.Parse(args); err != nil {
		return err
	}

	hiddenSizes, err := parseHiddenSizes(*hidden)
	if err != nil {
		return err
	}

	progress := NewProgress("autotrain", stdout, *quiet, *verbose)
	result, err := autoTrain(context.Background(), AutoTrainConfig{
		ArtifactsDir:        *artifacts,
		Rounds:              *rounds,
		MaxFailedPromotions: *maxFailed,
		EvalGames:           *evalGames,
		BaselineGames:       *baselineGames,
		WarmupRounds:        *warmup,
		TopK:                *topK,
		EvalSimulations:     *evalSimulations,
		SearchMode:          *searchMode,
		BaseExperiment: ExperimentConfig{
			Hidden:        hiddenSizes,
			Epochs:        *epochs,
			LearningRate:  *learningRate,
			SelfPlayGames: *gamesPerRound,
			Simulations:   *simulations,
		},
		Seed:     *seed,
		Progress: progress,
	})
	if err != nil {
		return err
	}
	if result.Best != nil {
		progress.Finalf("best_run=%s best_model=%s history_entries=%d", result.Best.RunID, result.Best.ModelPath, len(result.History))
	}
	return nil
}
