package connect4

import (
	"context"
	"math"
	"math/rand"
)

type DenseTrainer struct {
	Model        *DenseModel
	LearningRate float64
	Random       *rand.Rand
}

func (t *DenseTrainer) Train(ctx context.Context, batch []TrainingSample) error {
	if t == nil || t.Model == nil {
		return ErrNoAgent
	}
	if err := t.Model.Validate(); err != nil {
		return err
	}
	if len(batch) == 0 {
		return ErrReplayEmpty
	}

	learningRate := t.LearningRate
	if learningRate <= 0 {
		learningRate = 0.05
	}

	order := make([]int, len(batch))
	for i := range order {
		order[i] = i
	}
	rng := t.Random
	if rng == nil {
		rng = rand.New(rand.NewSource(1))
	}
	rng.Shuffle(len(order), func(i, j int) {
		order[i], order[j] = order[j], order[i]
	})

	for _, idx := range order {
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := t.trainSample(batch[idx], learningRate); err != nil {
			return err
		}
	}
	return nil
}

func (t *DenseTrainer) trainSample(sample TrainingSample, learningRate float64) error {
	if len(sample.State.Data) != t.Model.InputSize {
		return ErrInvalidInputShape
	}

	input := make([]float64, len(sample.State.Data))
	for i, value := range sample.State.Data {
		input[i] = float64(value)
	}

	layerInputs := make([][]float64, len(t.Model.Layers))
	layerOutputs := make([][]float64, len(t.Model.Layers))
	values := input
	for i, layer := range t.Model.Layers {
		layerInputs[i] = append([]float64(nil), values...)
		output := make([]float64, len(layer.Bias))
		for neuron := range layer.Bias {
			sum := layer.Bias[neuron]
			for j, weight := range layer.Weights[neuron] {
				sum += values[j] * weight
			}
			output[neuron] = applyActivation(sum, layer.Activation)
		}
		layerOutputs[i] = output
		values = output
	}

	final := layerOutputs[len(layerOutputs)-1]
	var logits [Columns]float64
	copy(logits[:], final[:Columns])
	policy := softmax(logits)
	value := math.Tanh(final[Columns])

	delta := make([]float64, len(final))
	for i := 0; i < Columns; i++ {
		delta[i] = policy[i] - sample.PolicyTarget[i]
	}
	delta[Columns] = (value - sample.Outcome) * (1 - value*value)

	for layerIndex := len(t.Model.Layers) - 1; layerIndex >= 0; layerIndex-- {
		layer := &t.Model.Layers[layerIndex]
		inputs := layerInputs[layerIndex]

		var prevDelta []float64
		if layerIndex > 0 {
			prevDelta = make([]float64, len(inputs))
			for inputIndex := range inputs {
				total := 0.0
				for neuron := range layer.Weights {
					total += delta[neuron] * layer.Weights[neuron][inputIndex]
				}
				prevDelta[inputIndex] = total * activationDerivative(layerOutputs[layerIndex-1][inputIndex], t.Model.Layers[layerIndex-1].Activation)
			}
		}

		for neuron := range layer.Weights {
			for inputIndex := range layer.Weights[neuron] {
				layer.Weights[neuron][inputIndex] -= learningRate * delta[neuron] * inputs[inputIndex]
			}
			layer.Bias[neuron] -= learningRate * delta[neuron]
		}

		delta = prevDelta
	}

	return nil
}

func activationDerivative(output float64, activation string) float64 {
	switch activation {
	case "", "linear":
		return 1
	case "relu":
		if output > 0 {
			return 1
		}
		return 0
	case "tanh":
		return 1 - output*output
	default:
		return 1
	}
}
