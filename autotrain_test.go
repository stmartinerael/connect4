package main

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestDecidePromotion(t *testing.T) {
	best := &RunPointer{RunID: "run-001"}
	promoted := decidePromotion(best, MatchSummary{Player1Wins: 6, Player2Wins: 4}, 0.55, 0)
	if !promoted.Promoted {
		t.Fatalf("expected promotion for strong candidate: %+v", promoted)
	}

	rejected := decidePromotion(best, MatchSummary{Player1Wins: 5, Player2Wins: 5}, 0.55, 2)
	if rejected.Promoted {
		t.Fatalf("expected rejection at threshold: %+v", rejected)
	}
	if rejected.NonDrawWinRate != 0.5 {
		t.Fatalf("non-draw rate = %v, want 0.5", rejected.NonDrawWinRate)
	}
}

func TestAutoTrainWritesArtifactsAndResumes(t *testing.T) {
	tempDir := t.TempDir()
	config := defaultAutoTrainConfig()
	config.ArtifactsDir = tempDir
	config.Rounds = 1
	config.MaxFailedPromotions = 2
	config.EvalGames = 2
	config.BaselineGames = 1
	config.WarmupRounds = 1
	config.TopK = 1
	config.EvalSimulations = 4
	config.BaseExperiment = ExperimentConfig{
		Hidden:        []int{8},
		Epochs:        1,
		LearningRate:  0.05,
		SelfPlayGames: 2,
		Simulations:   4,
	}

	first, err := autoTrain(context.Background(), config)
	if err != nil {
		t.Fatalf("autoTrain first run error = %v", err)
	}
	if first.Best == nil {
		t.Fatalf("expected best pointer after first run")
	}
	assertFileExists(t, filepath.Join(tempDir, "best.json"))
	assertFileExists(t, filepath.Join(tempDir, "latest.json"))
	assertFileExists(t, filepath.Join(tempDir, historyFileName))
	assertFileExists(t, filepath.Join(tempDir, "runs", "run-001", "summary.json"))
	assertFileExists(t, filepath.Join(tempDir, "runs", "run-001", "replay.jsonl"))

	second, err := autoTrain(context.Background(), config)
	if err != nil {
		t.Fatalf("autoTrain second run error = %v", err)
	}
	if len(second.History) != 2 {
		t.Fatalf("history length = %d, want 2", len(second.History))
	}
	assertFileExists(t, filepath.Join(tempDir, "runs", "run-002", "summary.json"))
}

func TestRunAutoTrainCommand(t *testing.T) {
	tempDir := t.TempDir()
	var output bytes.Buffer
	err := run([]string{
		"autotrain",
		"-artifacts", tempDir,
		"-rounds", "1",
		"-max-failed-promotions", "1",
		"-eval-games", "2",
		"-baseline-games", "1",
		"-warmup-rounds", "1",
		"-top-k", "1",
		"-games-per-round", "2",
		"-simulations", "4",
		"-eval-simulations", "4",
		"-epochs", "1",
		"-hidden", "8",
		"-lr", "0.05",
		"-seed", "1",
	}, strings.NewReader(""), &output, &output)
	if err != nil {
		t.Fatalf("autotrain command error = %v", err)
	}
	if !strings.Contains(output.String(), "autotrain:") {
		t.Fatalf("expected autotrain progress output, got %q", output.String())
	}
	if !strings.Contains(output.String(), "best_run=") {
		t.Fatalf("expected best_run summary, got %q", output.String())
	}
	assertFileExists(t, filepath.Join(tempDir, "best.json"))
	assertFileExists(t, filepath.Join(tempDir, "latest.json"))
}

func assertFileExists(t *testing.T, path string) {
	t.Helper()
	if _, err := os.Stat(path); err != nil {
		t.Fatalf("expected %s to exist: %v", path, err)
	}
}
