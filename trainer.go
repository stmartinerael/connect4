package main

import (
	"context"
	"math"
	"math/rand"
)

type TrainConfig struct {
	Epochs       int
	LearningRate float64
	Random       *rand.Rand
}

func defaultTrainConfig() TrainConfig {
	return TrainConfig{
		Epochs:       5,
		LearningRate: 0.05,
		Random:       rand.New(rand.NewSource(1)),
	}
}

func (c TrainConfig) normalized() TrainConfig {
	out := c
	if out.Epochs <= 0 {
		out.Epochs = 5
	}
	if out.LearningRate <= 0 {
		out.LearningRate = 0.05
	}
	if out.Random == nil {
		out.Random = rand.New(rand.NewSource(1))
	}
	return out
}

func trainModel(ctx context.Context, model *DenseModel, samples []TrainingSample, config TrainConfig) error {
	if model == nil {
		return ErrNoAgent
	}
	if len(samples) == 0 {
		return ErrReplayEmpty
	}
	if err := model.Validate(); err != nil {
		return err
	}

	config = config.normalized()
	order := make([]int, len(samples))
	for i := range order {
		order[i] = i
	}

	for epoch := 0; epoch < config.Epochs; epoch++ {
		config.Random.Shuffle(len(order), func(i, j int) {
			order[i], order[j] = order[j], order[i]
		})
		for _, index := range order {
			if err := ctx.Err(); err != nil {
				return err
			}
			if err := trainSample(model, samples[index], config.LearningRate); err != nil {
				return err
			}
		}
	}
	return nil
}

func trainSample(model *DenseModel, sample TrainingSample, learningRate float64) error {
	if len(sample.State.Data) != model.InputSize {
		return ErrInvalidInputShape
	}

	input := make([]float64, len(sample.State.Data))
	for i, value := range sample.State.Data {
		input[i] = float64(value)
	}

	layerInputs := make([][]float64, len(model.Layers))
	layerOutputs := make([][]float64, len(model.Layers))
	values := input
	for i, layer := range model.Layers {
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

	for layerIndex := len(model.Layers) - 1; layerIndex >= 0; layerIndex-- {
		layer := &model.Layers[layerIndex]
		inputs := layerInputs[layerIndex]

		var prevDelta []float64
		if layerIndex > 0 {
			prevDelta = make([]float64, len(inputs))
			for inputIndex := range inputs {
				total := 0.0
				for neuron := range layer.Weights {
					total += delta[neuron] * layer.Weights[neuron][inputIndex]
				}
				prevDelta[inputIndex] = total * activationDerivative(layerOutputs[layerIndex-1][inputIndex], model.Layers[layerIndex-1].Activation)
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
