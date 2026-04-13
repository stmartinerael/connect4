package connect4

import (
	"context"
	"encoding/json"
	"math"
	"os"
)

type DenseLayer struct {
	Weights    [][]float64 `json:"weights"`
	Bias       []float64   `json:"bias"`
	Activation string      `json:"activation"`
}

type DenseModel struct {
	InputSize int          `json:"input_size"`
	Layers    []DenseLayer `json:"layers"`
}

func LoadDenseModel(path string) (*DenseModel, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}

	var model DenseModel
	if err := json.Unmarshal(data, &model); err != nil {
		return nil, err
	}
	if err := model.Validate(); err != nil {
		return nil, err
	}
	return &model, nil
}

func (m *DenseModel) Validate() error {
	if m == nil {
		return ErrInvalidModel
	}
	if m.InputSize <= 0 || len(m.Layers) == 0 {
		return ErrInvalidModel
	}

	inputSize := m.InputSize
	for _, layer := range m.Layers {
		if len(layer.Weights) == 0 || len(layer.Bias) != len(layer.Weights) {
			return ErrInvalidModel
		}
		if !isSupportedActivation(layer.Activation) {
			return ErrInvalidModel
		}
		for _, neuronWeights := range layer.Weights {
			if len(neuronWeights) != inputSize {
				return ErrInvalidModel
			}
		}
		inputSize = len(layer.Bias)
	}

	if inputSize != Columns+1 {
		return ErrInvalidModel
	}

	return nil
}

func (m *DenseModel) Predict(input EncodedState) (PolicyEvaluation, error) {
	if err := m.Validate(); err != nil {
		return PolicyEvaluation{}, err
	}
	if len(input.Data) != m.InputSize {
		return PolicyEvaluation{}, ErrInvalidInputShape
	}

	values := make([]float64, len(input.Data))
	for i, value := range input.Data {
		values[i] = float64(value)
	}

	for _, layer := range m.Layers {
		next := make([]float64, len(layer.Bias))
		for neuron := range layer.Bias {
			sum := layer.Bias[neuron]
			for idx, weight := range layer.Weights[neuron] {
				sum += values[idx] * weight
			}
			next[neuron] = applyActivation(sum, layer.Activation)
		}
		values = next
	}

	var logits [Columns]float64
	copy(logits[:], values[:Columns])
	policy := softmax(logits)
	value := math.Tanh(values[Columns])

	return PolicyEvaluation{
		Policy: policy,
		Value:  value,
	}, nil
}

type DensePolicyEvaluator struct {
	Model   *DenseModel
	Encoder StateEncoder
}

func (e DensePolicyEvaluator) Evaluate(ctx context.Context, position PositionView, perspective Player) (PolicyEvaluation, error) {
	if err := ctx.Err(); err != nil {
		return PolicyEvaluation{}, err
	}
	if e.Model == nil {
		return PolicyEvaluation{}, ErrNoAgent
	}

	encoder := e.Encoder
	if encoder == nil {
		encoder = PlaneEncoder{}
	}

	return e.Model.Predict(encoder.Encode(position, perspective))
}

type DenseEvaluatorBuilder struct {
	Path    string
	Encoder StateEncoder
}

func (b DenseEvaluatorBuilder) Build(ctx context.Context) (PolicyEvaluator, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	model, err := LoadDenseModel(b.Path)
	if err != nil {
		return nil, err
	}
	return DensePolicyEvaluator{
		Model:   model,
		Encoder: b.Encoder,
	}, nil
}

func isSupportedActivation(name string) bool {
	switch name {
	case "", "linear", "relu", "tanh":
		return true
	default:
		return false
	}
}

func applyActivation(value float64, name string) float64 {
	switch name {
	case "", "linear":
		return value
	case "relu":
		return math.Max(0, value)
	case "tanh":
		return math.Tanh(value)
	default:
		return value
	}
}

func softmax(logits [Columns]float64) [Columns]float64 {
	var out [Columns]float64
	maxLogit := logits[0]
	for _, value := range logits[1:] {
		if value > maxLogit {
			maxLogit = value
		}
	}

	total := 0.0
	for i, value := range logits {
		out[i] = math.Exp(value - maxLogit)
		total += out[i]
	}
	if total == 0 {
		uniform := 1.0 / float64(Columns)
		for i := range out {
			out[i] = uniform
		}
		return out
	}
	for i := range out {
		out[i] /= total
	}
	return out
}
