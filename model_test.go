package connect4

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestDenseModelPredictFromBiases(t *testing.T) {
	model := &DenseModel{
		InputSize: 3 * Rows * Columns,
		Layers: []DenseLayer{
			{
				Weights:    zeroWeights(Columns+1, 3*Rows*Columns),
				Bias:       []float64{3, 2, 1, 0, -1, -2, -3, 0.5},
				Activation: "linear",
			},
		},
	}

	evaluation, err := model.Predict(PlaneEncoder{}.Encode(NewBoard(), PlayerOne))
	if err != nil {
		t.Fatalf("Predict error = %v", err)
	}
	if evaluation.Policy[0] <= evaluation.Policy[1] {
		t.Fatalf("policy ordering = %v, want column 0 > column 1", evaluation.Policy)
	}
	if evaluation.Policy[1] <= evaluation.Policy[2] {
		t.Fatalf("policy ordering = %v, want column 1 > column 2", evaluation.Policy)
	}
	if got, want := evaluation.Value, math.Tanh(0.5); math.Abs(got-want) > 1e-9 {
		t.Fatalf("value = %v, want %v", got, want)
	}
}

func TestDenseModelValidateRejectsWrongOutputSize(t *testing.T) {
	model := &DenseModel{
		InputSize: 3 * Rows * Columns,
		Layers: []DenseLayer{
			{
				Weights:    zeroWeights(Columns, 3*Rows*Columns),
				Bias:       make([]float64, Columns),
				Activation: "linear",
			},
		},
	}

	if err := model.Validate(); !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("Validate error = %v, want %v", err, ErrInvalidModel)
	}
}

func TestDensePolicyEvaluatorUsesLoadedModel(t *testing.T) {
	path := writeTestModel(t, DenseModel{
		InputSize: 3 * Rows * Columns,
		Layers: []DenseLayer{
			{
				Weights:    zeroWeights(Columns+1, 3*Rows*Columns),
				Bias:       []float64{0, 0, 0, 4, 0, 0, 0, 0.25},
				Activation: "linear",
			},
		},
	})

	model, err := LoadDenseModel(path)
	if err != nil {
		t.Fatalf("LoadDenseModel error = %v", err)
	}
	evaluator := DensePolicyEvaluator{Model: model}

	evaluation, err := evaluator.Evaluate(context.Background(), NewBoard(), PlayerOne)
	if err != nil {
		t.Fatalf("Evaluate error = %v", err)
	}
	best := 0
	for column := 1; column < Columns; column++ {
		if evaluation.Policy[column] > evaluation.Policy[best] {
			best = column
		}
	}
	if best != 3 {
		t.Fatalf("best column = %d, want 3", best)
	}
	if got, want := evaluation.Value, math.Tanh(0.25); math.Abs(got-want) > 1e-9 {
		t.Fatalf("value = %v, want %v", got, want)
	}
}

func TestDenseEvaluatorBuilderHonorsContext(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	builder := DenseEvaluatorBuilder{Path: "ignored.json"}
	_, err := builder.Build(ctx)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("Build error = %v, want %v", err, context.Canceled)
	}
}

func zeroWeights(rows, columns int) [][]float64 {
	weights := make([][]float64, rows)
	for row := range weights {
		weights[row] = make([]float64, columns)
	}
	return weights
}

func writeTestModel(t *testing.T, model DenseModel) string {
	t.Helper()

	data, err := json.Marshal(model)
	if err != nil {
		t.Fatalf("Marshal error = %v", err)
	}

	path := filepath.Join(t.TempDir(), "model.json")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatalf("WriteFile error = %v", err)
	}
	return path
}
