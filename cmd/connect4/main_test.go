package main

import (
	"bytes"
	"path/filepath"
	"strings"
	"testing"

	connect4 "connect4"
)

func TestCLIWorkflow(t *testing.T) {
	tempDir := t.TempDir()
	replayPath := filepath.Join(tempDir, "selfplay.jsonl")
	modelPath := filepath.Join(tempDir, "model.json")

	var stdout bytes.Buffer
	if err := run([]string{"selfplay", "-out", replayPath, "-games", "2", "-simulations", "4", "-seed", "1"}, strings.NewReader(""), &stdout, &stdout); err != nil {
		t.Fatalf("selfplay error = %v", err)
	}
	if !strings.Contains(stdout.String(), "wrote") {
		t.Fatalf("unexpected selfplay output %q", stdout.String())
	}

	stdout.Reset()
	if err := run([]string{"train", "-replay", replayPath, "-out", modelPath, "-epochs", "1", "-hidden", "16", "-seed", "1"}, strings.NewReader(""), &stdout, &stdout); err != nil {
		t.Fatalf("train error = %v", err)
	}

	if _, err := connect4.LoadDenseModel(modelPath); err != nil {
		t.Fatalf("trained model did not load: %v", err)
	}

	stdout.Reset()
	if err := run([]string{"predict", "-model", modelPath, "-moves", "3,3,2"}, strings.NewReader(""), &stdout, &stdout); err != nil {
		t.Fatalf("predict error = %v", err)
	}
	if !strings.Contains(stdout.String(), "value=") {
		t.Fatalf("unexpected predict output %q", stdout.String())
	}

	stdout.Reset()
	if err := run([]string{"eval", "-player1", "mcts", "-player2", "random", "-model1", modelPath, "-games", "2", "-simulations", "4", "-seed", "1"}, strings.NewReader(""), &stdout, &stdout); err != nil {
		t.Fatalf("eval error = %v", err)
	}
	if !strings.Contains(stdout.String(), "games=2") {
		t.Fatalf("unexpected eval output %q", stdout.String())
	}

	stdout.Reset()
	if err := run([]string{"play", "-player1", "random", "-player2", "random", "-seed", "1"}, strings.NewReader(""), &stdout, &stdout); err != nil {
		t.Fatalf("play error = %v", err)
	}
	if !strings.Contains(stdout.String(), "result:") {
		t.Fatalf("unexpected play output %q", stdout.String())
	}
}
