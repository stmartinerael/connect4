package main

import (
	"bytes"
	"context"
	"errors"
	"io"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestBoardLastMoveAndColumnState(t *testing.T) {
	board := NewBoard()
	if _, ok := board.LastMove(); ok {
		t.Fatalf("empty board should not have last move")
	}
	if board.ColumnHeight(-1) != 0 || board.ColumnHeight(Columns) != 0 {
		t.Fatalf("out-of-range column height should be zero")
	}

	move, err := board.Apply(3)
	if err != nil {
		t.Fatalf("Apply error = %v", err)
	}
	last, ok := board.LastMove()
	if !ok || last != move {
		t.Fatalf("last move = %+v, %v want %+v, true", last, ok, move)
	}
	if board.ColumnHeight(3) != 1 {
		t.Fatalf("column height = %d, want 1", board.ColumnHeight(3))
	}
}

func TestRunUsageAndUnknownSubcommand(t *testing.T) {
	var output bytes.Buffer
	if err := run(nil, strings.NewReader(""), &output, &output); err != nil {
		t.Fatalf("run(nil) error = %v", err)
	}
	if !strings.Contains(output.String(), "Commands:") {
		t.Fatalf("expected usage output, got %q", output.String())
	}

	output.Reset()
	err := run([]string{"bogus"}, strings.NewReader(""), &output, &output)
	if err == nil || !strings.Contains(err.Error(), "unknown subcommand") {
		t.Fatalf("unexpected error = %v", err)
	}
	if !strings.Contains(output.String(), "Commands:") {
		t.Fatalf("expected usage for unknown command, got %q", output.String())
	}
}

func TestCLIHelpersAndParsing(t *testing.T) {
	var usage bytes.Buffer
	fs := newFlagSet("demo", &usage, "demo description")
	quiet, verbose := addVerbosityFlags(fs)
	if err := fs.Parse([]string{"-quiet", "-verbose"}); err != nil {
		t.Fatalf("Parse error = %v", err)
	}
	if !*quiet || !*verbose {
		t.Fatalf("verbosity flags not parsed")
	}
	fs.Usage()
	if !strings.Contains(usage.String(), "demo description") {
		t.Fatalf("expected custom usage, got %q", usage.String())
	}

	sizes, err := parseHiddenSizes("")
	if err != nil || len(sizes) != 2 || sizes[0] != 64 || sizes[1] != 64 {
		t.Fatalf("default hidden sizes = %v, %v", sizes, err)
	}
	sizes, err = parseHiddenSizes("32, 16")
	if err != nil || len(sizes) != 2 || sizes[0] != 32 || sizes[1] != 16 {
		t.Fatalf("parsed hidden sizes = %v, %v", sizes, err)
	}
	if _, err := parseHiddenSizes("4,0"); err == nil {
		t.Fatalf("expected invalid hidden-size error")
	}

	board, err := boardFromMoves("3,3,2")
	if err != nil {
		t.Fatalf("boardFromMoves error = %v", err)
	}
	if board.MoveCount() != 3 {
		t.Fatalf("move count = %d, want 3", board.MoveCount())
	}
	if _, err := boardFromMoves("3,wat"); err == nil || !strings.Contains(err.Error(), "invalid move token 2") {
		t.Fatalf("expected token error, got %v", err)
	}
	if _, err := boardFromMoves("0,0,0,0,0,0,0"); err == nil || !strings.Contains(err.Error(), "invalid move token 7") {
		t.Fatalf("expected full-column error, got %v", err)
	}
}

func TestControllerPathsAndPlayGameErrors(t *testing.T) {
	board := NewBoard()

	modelController := &Controller{Kind: "model", Random: rand.New(rand.NewSource(1))}
	move, err := modelController.selectModelMove(board)
	if err != nil {
		t.Fatalf("selectModelMove error = %v", err)
	}
	if !board.CanPlay(move) {
		t.Fatalf("model-selected move %d should be legal", move)
	}

	randomController := &Controller{Kind: "random"}
	terminal := NewBoard()
	terminal.result = Result{Status: StatusDraw}
	if _, err := randomController.selectRandomMove(terminal); err == nil {
		t.Fatalf("expected no-legal-moves error")
	}

	unknown := &Controller{Kind: "bogus"}
	if _, err := unknown.SelectMove(context.Background(), board); err == nil {
		t.Fatalf("expected unknown controller error")
	}

	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := modelController.SelectMove(cancelled, board); !errors.Is(err, context.Canceled) {
		t.Fatalf("expected canceled context, got %v", err)
	}

	if _, err := playGame(context.Background(), nil, randomController); !errors.Is(err, ErrNoAgent) {
		t.Fatalf("expected missing-agent error, got %v", err)
	}
}

func TestBuildControllerAndModelLoadingPaths(t *testing.T) {
	tempDir := t.TempDir()
	modelPath := filepath.Join(tempDir, "model.json")
	model := NewDenseModel(len(encodeBoard(NewBoard(), PlayerOne).Data), []int{8}, rand.New(rand.NewSource(1)))
	if err := SaveDenseModel(modelPath, model); err != nil {
		t.Fatalf("SaveDenseModel error = %v", err)
	}

	controller, err := buildController("human", "", 4, strings.NewReader(""), io.Discard, rand.New(rand.NewSource(1)), defaultSearchConfig())
	if err != nil || controller.Input == nil {
		t.Fatalf("human controller = %+v, %v", controller, err)
	}
	if _, err := buildController("model", "", 4, strings.NewReader(""), io.Discard, rand.New(rand.NewSource(1)), defaultSearchConfig()); err == nil {
		t.Fatalf("expected missing-model error")
	}
	controller, err = buildController("mcts", modelPath, 4, strings.NewReader(""), io.Discard, rand.New(rand.NewSource(1)), defaultSearchConfig())
	if err != nil || controller.Model == nil {
		t.Fatalf("mcts controller = %+v, %v", controller, err)
	}

	loaded, err := loadModelIfPresent("")
	if err != nil || loaded != nil {
		t.Fatalf("loadModelIfPresent(empty) = %+v, %v", loaded, err)
	}
	loaded, err = loadOrInitModel("", []int{8}, rand.New(rand.NewSource(1)))
	if err != nil || loaded == nil {
		t.Fatalf("loadOrInitModel(new) = %+v, %v", loaded, err)
	}
	loaded, err = loadOrInitModel(modelPath, nil, rand.New(rand.NewSource(1)))
	if err != nil || loaded == nil {
		t.Fatalf("loadOrInitModel(existing) = %+v, %v", loaded, err)
	}
}

func TestReplayAndModelFileErrorPaths(t *testing.T) {
	tempDir := t.TempDir()

	if _, err := ReadTrainingSamples(bytes.NewBufferString("{bad-json}\n")); err == nil {
		t.Fatalf("expected replay decode error")
	}
	if _, err := ReadTrainingSamplesFile(filepath.Join(tempDir, "missing.jsonl")); !errors.Is(err, ErrReplayEmpty) {
		t.Fatalf("expected empty replay error, got %v", err)
	}

	badModelPath := filepath.Join(tempDir, "bad-model.json")
	if err := os.WriteFile(badModelPath, []byte("{bad-json}"), 0o600); err != nil {
		t.Fatalf("WriteFile error = %v", err)
	}
	if _, err := LoadDenseModel(badModelPath); err == nil {
		t.Fatalf("expected load model error")
	}

	invalid := &DenseModel{InputSize: 0}
	if err := SaveDenseModel(filepath.Join(tempDir, "invalid.json"), invalid); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("expected invalid model error, got %v", err)
	}

	wrongActivation := &DenseModel{
		InputSize: 2,
		Layers: []DenseLayer{
			{Weights: [][]float64{{1, 1}}, Bias: []float64{0}, Activation: "bogus"},
			{Weights: [][]float64{make([]float64, 1), make([]float64, 1), make([]float64, 1), make([]float64, 1), make([]float64, 1), make([]float64, 1), make([]float64, 1), make([]float64, 1)}, Bias: make([]float64, Columns+1), Activation: "linear"},
		},
	}
	if err := wrongActivation.Validate(); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("expected activation validation error, got %v", err)
	}
}

func TestModelAndActivationHelpers(t *testing.T) {
	board := NewBoard()
	encoded := encodeBoard(board, NoPlayer)
	if len(encoded.Shape) != 3 || encoded.Shape[0] != 3 {
		t.Fatalf("unexpected encoded shape = %v", encoded.Shape)
	}
	values, err := encodedFloats(encoded, len(encoded.Data))
	if err != nil || len(values) != len(encoded.Data) {
		t.Fatalf("encodedFloats = %v, %v", values, err)
	}
	if _, err := encodedFloats(encoded, len(encoded.Data)+1); !errors.Is(err, ErrInvalidInputShape) {
		t.Fatalf("expected invalid input shape, got %v", err)
	}

	out := decodeModelOutput(make([]float64, Columns+1))
	if math.Abs(out.Value) > 1e-9 {
		t.Fatalf("expected zero value output, got %v", out.Value)
	}

	if !isSupportedActivation("relu") || isSupportedActivation("bogus") {
		t.Fatalf("activation support mismatch")
	}
	if applyActivation(-2, "relu") != 0 || math.Abs(applyActivation(0.5, "tanh")-math.Tanh(0.5)) > 1e-9 {
		t.Fatalf("unexpected activation output")
	}
	if activationDerivative(2, "linear") != 1 || activationDerivative(-1, "relu") != 0 {
		t.Fatalf("unexpected activation derivative")
	}
	if math.Abs(activationDerivative(0.5, "tanh")-(1-0.25)) > 1e-9 || activationDerivative(1, "bogus") != 1 {
		t.Fatalf("unexpected tanh/default derivative")
	}
	policy := softmax([Columns]float64{1, 1, 1, 1, 1, 1, 1})
	total := 0.0
	for _, value := range policy {
		total += value
	}
	if math.Abs(total-1) > 1e-9 {
		t.Fatalf("softmax total = %v, want 1", total)
	}
}

func TestSearchAndOutcomeHelpers(t *testing.T) {
	config := SearchConfig{}
	normalized := config.normalized()
	if normalized.Simulations <= 0 || normalized.Random == nil {
		t.Fatalf("normalized config = %+v", normalized)
	}
	terminal := NewBoard()
	terminal.result = Result{Status: StatusWon, Winner: PlayerOne}
	result, err := searchPosition(context.Background(), terminal, nil, SearchConfig{}, nil, "")
	if err != nil || result.Value != 1 {
		t.Fatalf("terminal search = %+v, %v", result, err)
	}

	mask := [Columns]bool{true, false, true}
	policy := normalizePolicy([Columns]float64{0, -1, 0}, mask)
	if math.Abs(policy[0]-0.5) > 1e-9 || math.Abs(policy[2]-0.5) > 1e-9 {
		t.Fatalf("uniform fallback policy = %v", policy)
	}

	if _, err := chooseAction([Columns]float64{}, [Columns]bool{}, rand.New(rand.NewSource(1)), false); !errors.Is(err, ErrNoLegalMoves) {
		t.Fatalf("expected no legal moves, got %v", err)
	}
	action, err := chooseAction([Columns]float64{0, 0, 1}, [Columns]bool{true, false, true}, rand.New(rand.NewSource(1)), true)
	if err != nil || action != 2 {
		t.Fatalf("stochastic action = %d, %v", action, err)
	}

	if outcomeValue(PlayerOne, Result{Status: StatusWon, Winner: PlayerTwo}) != -1 {
		t.Fatalf("expected loss value")
	}
	if outcomeValue(PlayerOne, Result{Status: StatusWon, Winner: NoPlayer}) != 0 {
		t.Fatalf("expected neutral no-winner value")
	}
	if outcomeValue(PlayerOne, Result{Status: StatusDraw}) != 0 || outcomeValue(PlayerOne, Result{Status: StatusInProgress}) != 0 {
		t.Fatalf("expected zero draw/in-progress value")
	}
}

func TestNormalizedConfigsAndCanceledSearch(t *testing.T) {
	trainConfig := TrainConfig{}
	if normalized := trainConfig.normalized(); normalized.Epochs <= 0 || normalized.LearningRate <= 0 || normalized.Random == nil {
		t.Fatalf("normalized train config = %+v", normalized)
	}
	selfPlayConfig := SelfPlayConfig{}
	if normalized := selfPlayConfig.normalized(); normalized.Games <= 0 || normalized.Search.Simulations <= 0 {
		t.Fatalf("normalized self-play config = %+v", normalized)
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := searchPosition(ctx, NewBoard(), nil, defaultSearchConfig(), nil, ""); !errors.Is(err, context.Canceled) {
		t.Fatalf("expected canceled search, got %v", err)
	}
}

func TestProgressReplayAndStatusHelpers(t *testing.T) {
	var output bytes.Buffer
	progress := NewProgress("quiet", &output, true, false)
	progress.Startf("hello")
	progress.Maybef("hidden")
	progress.Finalf("done")
	if strings.Contains(output.String(), "hidden") || !strings.Contains(output.String(), "done") {
		t.Fatalf("unexpected quiet progress output %q", output.String())
	}

	if Player(99).String() != "none" || !strings.Contains(Status(99).String(), "status(") {
		t.Fatalf("unexpected helper strings")
	}
}

func TestReadTrainingSamplesRoundTrip(t *testing.T) {
	samples := []TrainingSample{{
		State:        encodeBoard(NewBoard(), PlayerOne),
		PolicyTarget: [Columns]float64{1, 0, 0, 0, 0, 0, 0},
		Outcome:      1,
		Player:       PlayerOne,
	}}
	var buf bytes.Buffer
	if err := WriteTrainingSamples(&buf, samples); err != nil {
		t.Fatalf("WriteTrainingSamples error = %v", err)
	}
	readBack, err := ReadTrainingSamples(&buf)
	if err != nil {
		t.Fatalf("ReadTrainingSamples error = %v", err)
	}
	if len(readBack) != 1 || readBack[0].Outcome != 1 {
		t.Fatalf("unexpected round-trip samples = %+v", readBack)
	}
}

func TestDenseModelSaveLoadAndPredictShapeErrors(t *testing.T) {
	tempDir := t.TempDir()
	path := filepath.Join(tempDir, "model.json")
	model := NewDenseModel(len(encodeBoard(NewBoard(), PlayerOne).Data), []int{8}, rand.New(rand.NewSource(1)))
	if err := SaveDenseModel(path, model); err != nil {
		t.Fatalf("SaveDenseModel error = %v", err)
	}
	loaded, err := LoadDenseModel(path)
	if err != nil {
		t.Fatalf("LoadDenseModel error = %v", err)
	}
	if _, err := loaded.Predict(EncodedState{Data: []float32{1}}); !errors.Is(err, ErrInvalidInputShape) {
		t.Fatalf("expected invalid input shape, got %v", err)
	}
}
