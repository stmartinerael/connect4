package main

import (
	"context"
	"math"
	"math/rand"
)

// TrainConfig controls dense-model training over replay samples.
type TrainConfig struct {
	Epochs       int
	LearningRate float64
	Random       *rand.Rand
	Progress     *Progress
}

// EpochMetrics captures the aggregate losses for one epoch.
type EpochMetrics struct {
	PolicyLoss float64
	ValueLoss  float64
	Samples    int
}

// defaultTrainConfig returns the standard training defaults.
func defaultTrainConfig() TrainConfig {
	return TrainConfig{
		Epochs:       5,
		LearningRate: 0.05,
		Random:       rand.New(rand.NewSource(1)),
	}
}

// normalized fills in any unset training defaults.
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

// trainModel trains the model in place and returns one metrics record per epoch.
func trainModel(ctx context.Context, model *DenseModel, samples []TrainingSample, config TrainConfig) ([]EpochMetrics, error) {
	if model == nil {
		return nil, ErrNoAgent
	}
	if len(samples) == 0 {
		return nil, ErrReplayEmpty
	}
	if err := model.Validate(); err != nil {
		return nil, err
	}

	config = config.normalized()
	order := make([]int, len(samples))
	metrics := make([]EpochMetrics, 0, config.Epochs)
	for i := range order {
		order[i] = i
	}

	for epoch := 0; epoch < config.Epochs; epoch++ {
		if config.Progress != nil {
			config.Progress.Maybef("epoch %d/%d", epoch+1, config.Epochs)
		}
		config.Random.Shuffle(len(order), func(i, j int) {
			order[i], order[j] = order[j], order[i]
		})
		epochMetrics := EpochMetrics{Samples: len(samples)}
		for sampleIndex, index := range order {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			if config.Progress != nil {
				config.Progress.Maybef("epoch %d/%d sample %d/%d", epoch+1, config.Epochs, sampleIndex+1, len(samples))
			}
			policyLoss, valueLoss, err := trainSample(model, samples[index], config.LearningRate)
			if err != nil {
				return nil, err
			}
			epochMetrics.PolicyLoss += policyLoss
			epochMetrics.ValueLoss += valueLoss
		}
		epochMetrics.PolicyLoss /= float64(len(samples))
		epochMetrics.ValueLoss /= float64(len(samples))
		metrics = append(metrics, epochMetrics)
		if config.Progress != nil {
			config.Progress.Maybef("epoch %d/%d policy_loss=%.4f value_loss=%.4f samples=%d", epoch+1, config.Epochs, epochMetrics.PolicyLoss, epochMetrics.ValueLoss, epochMetrics.Samples)
		}
	}
	return metrics, nil
}

// trainSample performs one SGD update and reports the pre-update losses.
func trainSample(model *DenseModel, sample TrainingSample, learningRate float64) (float64, float64, error) {
	if len(sample.State.Data) != model.InputSize {
		return 0, 0, ErrInvalidInputShape
	}

	input := make([]float64, len(sample.State.Data))
	for i, value := range sample.State.Data {
		input[i] = float64(value)
	}

	// Forward pass through the network to capture layer inputs and activations.
	layerInputs, layerOutputs := forwardDenseModel(model, input)

	final := layerOutputs[len(layerOutputs)-1]
	var logits [Columns]float64
	copy(logits[:], final[:Columns])
	policy := softmax(logits)
	value := math.Tanh(final[Columns])
	policyLoss := crossEntropyLoss(policy, sample.PolicyTarget)
	valueLoss := squaredLoss(value, sample.Outcome)

	// Output-layer delta combines policy and value heads.
	delta := outputDelta(final, policy, sample.PolicyTarget, value, sample.Outcome)

	for layerIndex := len(model.Layers) - 1; layerIndex >= 0; layerIndex-- {
		layer := &model.Layers[layerIndex]
		inputs := layerInputs[layerIndex]
		prevDelta := hiddenDelta(model, layerIndex, delta, inputs, layerOutputs)

		for neuron := range layer.Weights {
			for inputIndex := range layer.Weights[neuron] {
				layer.Weights[neuron][inputIndex] -= learningRate * delta[neuron] * inputs[inputIndex]
			}
			layer.Bias[neuron] -= learningRate * delta[neuron]
		}

		delta = prevDelta
	}

	return policyLoss, valueLoss, nil
}

// forwardDenseModel returns both layer inputs and activations for backpropagation.
func forwardDenseModel(model *DenseModel, input []float64) ([][]float64, [][]float64) {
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
	return layerInputs, layerOutputs
}

// outputDelta builds the final-layer gradient for the policy and value heads.
func outputDelta(final []float64, policy [Columns]float64, target [Columns]float64, value, outcome float64) []float64 {
	delta := make([]float64, len(final))
	for i := 0; i < Columns; i++ {
		delta[i] = policy[i] - target[i]
	}
	delta[Columns] = (value - outcome) * (1 - value*value)
	return delta
}

// hiddenDelta propagates gradients into the previous hidden layer.
func hiddenDelta(model *DenseModel, layerIndex int, delta, inputs []float64, layerOutputs [][]float64) []float64 {
	if layerIndex == 0 {
		return nil
	}
	prevDelta := make([]float64, len(inputs))
	for inputIndex := range inputs {
		total := 0.0
		for neuron := range model.Layers[layerIndex].Weights {
			total += delta[neuron] * model.Layers[layerIndex].Weights[neuron][inputIndex]
		}
		prevDelta[inputIndex] = total * activationDerivative(layerOutputs[layerIndex-1][inputIndex], model.Layers[layerIndex-1].Activation)
	}
	return prevDelta
}

// crossEntropyLoss computes the policy loss for one sample.
func crossEntropyLoss(policy, target [Columns]float64) float64 {
	loss := 0.0
	for i := 0; i < Columns; i++ {
		if target[i] <= 0 {
			continue
		}
		loss -= target[i] * math.Log(policy[i]+1e-12)
	}
	return loss
}

// squaredLoss computes the value loss for one sample.
func squaredLoss(predicted, target float64) float64 {
	diff := predicted - target
	return diff * diff
}

// activationDerivative returns the derivative for one activation output.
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
