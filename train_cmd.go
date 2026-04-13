package main

import (
	"context"
	"io"
	"math/rand"
)

// runTrain executes the dense-model training command.
func runTrain(args []string, stdout, stderr io.Writer) error {
	fs := newFlagSet("train", stderr, "Train or update a dense model from replay samples.")
	input := fs.String("replay", defaultReplayFile, "input replay file")
	modelPath := fs.String("model", "", "existing model checkpoint")
	output := fs.String("out", defaultModelFile, "output model path")
	epochs := fs.Int("epochs", 5, "epochs over replay data")
	learningRate := fs.Float64("lr", 0.05, "learning rate")
	hidden := fs.String("hidden", "64,64", "comma-separated hidden sizes when initializing a new model")
	seed := fs.Int64("seed", 1, "random seed")
	quiet, verbose := addVerbosityFlags(fs)
	if err := fs.Parse(args); err != nil {
		return err
	}

	progress := NewProgress("train", stdout, *quiet, *verbose)
	progress.Startf("starting replay=%s out=%s epochs=%d lr=%.4f hidden=%s seed=%d", *input, *output, *epochs, *learningRate, *hidden, *seed)

	samples, err := ReadTrainingSamplesFile(*input)
	if err != nil {
		return err
	}
	if len(samples) == 0 {
		return ErrReplayEmpty
	}

	hiddenSizes, err := parseHiddenSizes(*hidden)
	if err != nil {
		return err
	}
	model, err := loadOrInitModel(*modelPath, hiddenSizes, rand.New(rand.NewSource(*seed)))
	if err != nil {
		return err
	}
	progress.Maybef("samples=%d input_size=%d layers=%d", len(samples), model.InputSize, len(model.Layers))

	metrics, err := trainModel(context.Background(), model, samples, TrainConfig{
		Epochs:       *epochs,
		LearningRate: *learningRate,
		Random:       rand.New(rand.NewSource(*seed)),
		Progress:     progress,
	})
	if err != nil {
		return err
	}
	if err := ensureArtifactDir(*output); err != nil {
		return err
	}
	if err := SaveDenseModel(*output, model); err != nil {
		return err
	}
	final := metrics[len(metrics)-1]
	progress.Finalf("samples=%d epochs=%d policy_loss=%.4f value_loss=%.4f out=%s", len(samples), *epochs, final.PolicyLoss, final.ValueLoss, *output)
	return nil
}
