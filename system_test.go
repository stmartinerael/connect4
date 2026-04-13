package main

import (
	"bufio"
	"bytes"
	"context"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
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

	_, err = trainModel(context.Background(), model, []TrainingSample{{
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

func TestSelfPlayConfigRespectsExplicitRootNoiseOff(t *testing.T) {
	config := SelfPlayConfig{
		Games: 1,
		Search: SearchConfig{
			EnableRootNoise: false,
		},
	}
	if got := config.normalized().Search.EnableRootNoise; got {
		t.Fatalf("normalized root noise = %v, want false", got)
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
	assertContains(t, runCLI(t, "", "help"), "Commands:")
	assertContains(t, runCLI(t, "", "selfplay", "-out", replayPath, "-games", "2", "-simulations", "4", "-seed", "1"), "selfplay:")
	trainOutput := runCLI(t, "", "train", "-replay", replayPath, "-out", modelPath, "-epochs", "1", "-hidden", "16", "-seed", "1")
	assertContains(t, trainOutput, "train:")
	assertContains(t, trainOutput, "policy_loss=")
	assertContains(t, runCLI(t, "", "predict", "-model", modelPath, "-moves", "3,3,2"), "value=")
	assertContains(t, runCLI(t, "", "eval", "-player1", "mcts", "-player2", "random", "-model1", modelPath, "-games", "2", "-simulations", "4"), "games=2")
	assertContains(t, runCLI(t, "", "play", "-player1", "random", "-player2", "random", "-seed", "1"), "result=")
}

func TestQuietModeSuppressesPeriodicProgress(t *testing.T) {
	tempDir := t.TempDir()
	replayPath := filepath.Join(tempDir, "selfplay.jsonl")

	var output bytes.Buffer
	if err := run([]string{"selfplay", "-out", replayPath, "-games", "2", "-simulations", "4", "-quiet"}, strings.NewReader(""), &output, &output); err != nil {
		t.Fatalf("selfplay error = %v", err)
	}
	if strings.Contains(output.String(), "game 1/2") {
		t.Fatalf("quiet output should suppress periodic progress: %q", output.String())
	}
	if !strings.Contains(output.String(), "wrote_samples=") {
		t.Fatalf("quiet output should keep final summary: %q", output.String())
	}
}

func TestCLITrainMissingReplay(t *testing.T) {
	err := runCLIError("", "train", "-replay", filepath.Join(t.TempDir(), "missing.jsonl"))
	if err == nil {
		t.Fatalf("expected missing replay error")
	}
}

func TestCLIRejectsInvalidHiddenSizes(t *testing.T) {
	replayPath := filepath.Join(t.TempDir(), "selfplay.jsonl")
	if err := WriteTrainingSamplesFile(replayPath, []TrainingSample{{
		State:        encodeBoard(NewBoard(), PlayerOne),
		PolicyTarget: [Columns]float64{1, 0, 0, 0, 0, 0, 0},
		Outcome:      1,
		Player:       PlayerOne,
	}}); err != nil {
		t.Fatalf("WriteTrainingSamplesFile error = %v", err)
	}

	err := runCLIError("", "train", "-replay", replayPath, "-hidden", "64,bad")
	if err == nil || !strings.Contains(err.Error(), "invalid -hidden value") {
		t.Fatalf("expected invalid hidden-size error, got %v", err)
	}
}

func TestCLIRejectsUnknownController(t *testing.T) {
	err := runCLIError("", "eval", "-player1", "bogus")
	if err == nil || !strings.Contains(err.Error(), "unknown controller") {
		t.Fatalf("expected unknown controller error, got %v", err)
	}
}

func TestCLIModelControllerRequiresModel(t *testing.T) {
	err := runCLIError("", "play", "-player1", "model", "-player2", "random")
	if err == nil || !strings.Contains(err.Error(), "requires -model") {
		t.Fatalf("expected missing model error, got %v", err)
	}
}

func TestCLIMalformedReplayFails(t *testing.T) {
	replayPath := filepath.Join(t.TempDir(), "bad.jsonl")
	if err := os.WriteFile(replayPath, []byte("{not-json}\n"), 0o600); err != nil {
		t.Fatalf("WriteFile error = %v", err)
	}

	err := runCLIError("", "train", "-replay", replayPath)
	if err == nil {
		t.Fatalf("expected malformed replay error")
	}
}

func TestCLIMalformedMovesFail(t *testing.T) {
	modelPath := filepath.Join(t.TempDir(), "model.json")
	model := NewDenseModel(len(encodeBoard(NewBoard(), PlayerOne).Data), []int{8}, rand.New(rand.NewSource(1)))
	if err := SaveDenseModel(modelPath, model); err != nil {
		t.Fatalf("SaveDenseModel error = %v", err)
	}

	err := runCLIError("", "predict", "-model", modelPath, "-moves", "3,nope")
	if err == nil || !strings.Contains(err.Error(), "invalid move token 2") {
		t.Fatalf("expected malformed moves error, got %v", err)
	}
}

func TestProgressMaybeHonorsInterval(t *testing.T) {
	var output bytes.Buffer
	progress := NewProgress("test", &output, false, false)
	progress.Maybef("first")
	first := output.String()
	if first == "" {
		t.Fatalf("expected first progress output")
	}
	progress.Maybef("second")
	if output.String() != first {
		t.Fatalf("unexpected second output before interval: %q", output.String())
	}
	time.Sleep(progressInterval)
	progress.Maybef("third")
	if !strings.Contains(output.String(), "third") {
		t.Fatalf("expected output after interval, got %q", output.String())
	}
}

func bufioReader(input string) *bufio.Reader {
	return bufio.NewReader(strings.NewReader(input))
}

func runCLI(t *testing.T, input string, args ...string) string {
	t.Helper()
	var output bytes.Buffer
	if err := run(args, strings.NewReader(input), &output, &output); err != nil {
		t.Fatalf("%s error = %v", strings.Join(args, " "), err)
	}
	return output.String()
}

func runCLIError(input string, args ...string) error {
	var output bytes.Buffer
	return run(args, strings.NewReader(input), &output, &output)
}

func assertContains(t *testing.T, output, want string) {
	t.Helper()
	if !strings.Contains(output, want) {
		t.Fatalf("expected %q in output %q", want, output)
	}
}
