package main

import (
	"bufio"
	"bytes"
	"context"
	"math"
	"math/rand"
	"path/filepath"
	"strings"
	"testing"
)

func TestPredictBoardWithNilModelUsesUniformPolicy(t *testing.T) {
	board := NewBoard()
	output, err := predictBoard(nil, board, PlayerOne)
	if err != nil {
		t.Fatalf("predictBoard error = %v", err)
	}
	for _, value := range output.Policy {
		if math.Abs(value-(1.0/float64(Columns))) > 1e-9 {
			t.Fatalf("policy = %v, want uniform", output.Policy)
		}
	}
}

func TestTrainModelImprovesTargetedOutput(t *testing.T) {
	encoded := encodeBoard(NewBoard(), PlayerOne)
	model := NewDenseModel(len(encoded.Data), nil, rand.New(rand.NewSource(1)))
	for row := range model.Layers[0].Weights {
		for column := range model.Layers[0].Weights[row] {
			model.Layers[0].Weights[row][column] = 0
		}
		model.Layers[0].Bias[row] = 0
	}

	before, err := model.Predict(encoded)
	if err != nil {
		t.Fatalf("Predict error = %v", err)
	}

	err = trainModel(context.Background(), model, []TrainingSample{{
		State:        encoded,
		PolicyTarget: [Columns]float64{0, 0, 0, 1, 0, 0, 0},
		Outcome:      1,
		Player:       PlayerOne,
	}}, TrainConfig{
		Epochs:       1,
		LearningRate: 0.25,
		Random:       rand.New(rand.NewSource(1)),
	})
	if err != nil {
		t.Fatalf("trainModel error = %v", err)
	}

	after, err := model.Predict(encoded)
	if err != nil {
		t.Fatalf("Predict error = %v", err)
	}
	if after.Policy[3] <= before.Policy[3] || after.Value <= before.Value {
		t.Fatalf("training did not improve target output: before=%+v after=%+v", before, after)
	}
}

func TestSelfPlayProducesSamplesAndUsesNoisePath(t *testing.T) {
	config := defaultSelfPlayConfig()
	config.Games = 1
	config.Search.Simulations = 4
	config.Search.Random = rand.New(rand.NewSource(1))

	episode, err := playSelfGame(context.Background(), nil, config)
	if err != nil {
		t.Fatalf("playSelfGame error = %v", err)
	}
	if len(episode.Samples) == 0 {
		t.Fatalf("expected self-play samples")
	}
	for _, sample := range episode.Samples {
		want := outcomeValue(sample.Player, episode.Result)
		if sample.Outcome != want {
			t.Fatalf("sample outcome = %v, want %v", sample.Outcome, want)
		}
	}
}

func TestHumanControllerRetries(t *testing.T) {
	controller := &Controller{
		Kind:   "human",
		Input:  bufioReader("bad\n9\n3\n"),
		Output: &bytes.Buffer{},
	}
	move, err := controller.SelectMove(context.Background(), NewBoard())
	if err != nil {
		t.Fatalf("SelectMove error = %v", err)
	}
	if move != 3 {
		t.Fatalf("move = %d, want 3", move)
	}
}

func TestCLIWorkflowAndHelp(t *testing.T) {
	tempDir := t.TempDir()
	replayPath := filepath.Join(tempDir, "selfplay.jsonl")
	modelPath := filepath.Join(tempDir, "model.json")

	var output bytes.Buffer
	if err := run([]string{"help"}, strings.NewReader(""), &output, &output); err != nil {
		t.Fatalf("help error = %v", err)
	}
	if !strings.Contains(output.String(), "Commands:") {
		t.Fatalf("unexpected help output %q", output.String())
	}

	output.Reset()
	if err := run([]string{"selfplay", "-out", replayPath, "-games", "2", "-simulations", "4", "-seed", "1"}, strings.NewReader(""), &output, &output); err != nil {
		t.Fatalf("selfplay error = %v", err)
	}
	output.Reset()
	if err := run([]string{"train", "-replay", replayPath, "-out", modelPath, "-epochs", "1", "-hidden", "16", "-seed", "1"}, strings.NewReader(""), &output, &output); err != nil {
		t.Fatalf("train error = %v", err)
	}
	output.Reset()
	if err := run([]string{"predict", "-model", modelPath, "-moves", "3,3,2"}, strings.NewReader(""), &output, &output); err != nil {
		t.Fatalf("predict error = %v", err)
	}
	if !strings.Contains(output.String(), "value=") {
		t.Fatalf("unexpected predict output %q", output.String())
	}
	output.Reset()
	if err := run([]string{"eval", "-player1", "mcts", "-player2", "random", "-model1", modelPath, "-games", "2", "-simulations", "4"}, strings.NewReader(""), &output, &output); err != nil {
		t.Fatalf("eval error = %v", err)
	}
	if !strings.Contains(output.String(), "games=2") {
		t.Fatalf("unexpected eval output %q", output.String())
	}
	output.Reset()
	if err := run([]string{"play", "-player1", "random", "-player2", "random", "-seed", "1"}, strings.NewReader(""), &output, &output); err != nil {
		t.Fatalf("play error = %v", err)
	}
	if !strings.Contains(output.String(), "result:") {
		t.Fatalf("unexpected play output %q", output.String())
	}
}

func TestCLITrainMissingReplay(t *testing.T) {
	var output bytes.Buffer
	err := run([]string{"train", "-replay", filepath.Join(t.TempDir(), "missing.jsonl")}, strings.NewReader(""), &output, &output)
	if err == nil {
		t.Fatalf("expected missing replay error")
	}
}

func bufioReader(input string) *bufio.Reader {
	return bufio.NewReader(strings.NewReader(input))
}
