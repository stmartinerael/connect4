package main

import (
	"encoding/json"
	"math"
	"math/rand"
	"os"
)

// EncodedState is the flattened model input for one board position.
type EncodedState struct {
	Shape []int     `json:"shape"`
	Data  []float32 `json:"data"`
}

// encodeBoard converts a board into three planes: self, opponent, and side to move.
func encodeBoard(board Board, perspective Player) EncodedState {
	if !perspective.Valid() {
		perspective = board.NextPlayer()
	}

	data := make([]float32, 0, Rows*Columns*3)
	opponent := perspective.Opponent()
	for plane := 0; plane < 3; plane++ {
		for row := Rows - 1; row >= 0; row-- {
			for column := 0; column < Columns; column++ {
				cell := board.At(row, column)
				var value float32
				switch plane {
				case 0:
					if cell == perspective {
						value = 1
					}
				case 1:
					if cell == opponent {
						value = 1
					}
				case 2:
					if board.NextPlayer() == perspective {
						value = 1
					}
				}
				data = append(data, value)
			}
		}
	}

	return EncodedState{
		Shape: []int{3, Rows, Columns},
		Data:  data,
	}
}

// DenseLayer is one fully connected layer in the JSON checkpoint format.
type DenseLayer struct {
	Weights    [][]float64 `json:"weights"`
	Bias       []float64   `json:"bias"`
	Activation string      `json:"activation"`
}

// DenseModel is the full in-memory checkpoint used by the CLI.
type DenseModel struct {
	InputSize int          `json:"input_size"`
	Layers    []DenseLayer `json:"layers"`
}

// ModelOutput contains the policy distribution and scalar value head.
type ModelOutput struct {
	Policy [Columns]float64
	Value  float64
}

// LoadDenseModel reads and validates one JSON checkpoint from disk.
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

// SaveDenseModel validates and writes one JSON checkpoint to disk.
func SaveDenseModel(path string, model *DenseModel) error {
	if err := model.Validate(); err != nil {
		return err
	}
	data, err := json.MarshalIndent(model, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o600)
}

// NewDenseModel creates a new randomly initialized dense network.
func NewDenseModel(inputSize int, hidden []int, rng *rand.Rand) *DenseModel {
	if rng == nil {
		rng = rand.New(rand.NewSource(1))
	}

	sizes := make([]int, 0, len(hidden)+2)
	sizes = append(sizes, inputSize)
	sizes = append(sizes, hidden...)
	sizes = append(sizes, Columns+1)

	layers := make([]DenseLayer, 0, len(sizes)-1)
	for index := 0; index < len(sizes)-1; index++ {
		inSize := sizes[index]
		outSize := sizes[index+1]
		layer := DenseLayer{
			Weights:    make([][]float64, outSize),
			Bias:       make([]float64, outSize),
			Activation: "relu",
		}
		if index == len(sizes)-2 {
			layer.Activation = "linear"
		}

		scale := math.Sqrt(2.0 / float64(inSize+outSize))
		for row := 0; row < outSize; row++ {
			layer.Weights[row] = make([]float64, inSize)
			for column := 0; column < inSize; column++ {
				layer.Weights[row][column] = (rng.Float64()*2 - 1) * scale
			}
		}
		layers = append(layers, layer)
	}

	return &DenseModel{
		InputSize: inputSize,
		Layers:    layers,
	}
}

// Validate checks that the model shape and activations match the expected output size.
func (m *DenseModel) Validate() error {
	if m == nil || m.InputSize <= 0 || len(m.Layers) == 0 {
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
		for _, neuron := range layer.Weights {
			if len(neuron) != inputSize {
				return ErrInvalidModel
			}
		}
		inputSize = len(layer.Bias)
	}

	if inputSize != Columns+1 {
		return ErrInvalidModel
	}
	last := m.Layers[len(m.Layers)-1]
	if last.Activation != "" && last.Activation != "linear" {
		return ErrInvalidModel
	}
	return nil
}

// Predict runs one forward pass over an encoded board position.
func (m *DenseModel) Predict(encoded EncodedState) (ModelOutput, error) {
	if err := m.Validate(); err != nil {
		return ModelOutput{}, err
	}
	values, err := encodedFloats(encoded, m.InputSize)
	if err != nil {
		return ModelOutput{}, err
	}
	_, outputs := forwardDenseModel(m, values)
	return decodeModelOutput(outputs[len(outputs)-1]), nil
}

// predictBoard returns model output when a model exists, or a uniform policy otherwise.
func predictBoard(model *DenseModel, board Board, perspective Player) (ModelOutput, error) {
	if model == nil {
		mask := board.LegalMoveMask()
		var policy [Columns]float64
		count := 0
		for column, legal := range mask {
			if legal {
				policy[column] = 1
				count++
			}
		}
		if count == 0 {
			return ModelOutput{}, ErrNoLegalMoves
		}
		for column := range policy {
			policy[column] /= float64(count)
		}
		return ModelOutput{Policy: policy}, nil
	}

	return model.Predict(encodeBoard(board, perspective))
}

// encodedFloats converts one encoded state into the float slice used by the model.
func encodedFloats(encoded EncodedState, inputSize int) ([]float64, error) {
	if len(encoded.Data) != inputSize {
		return nil, ErrInvalidInputShape
	}
	values := make([]float64, len(encoded.Data))
	for i, value := range encoded.Data {
		values[i] = float64(value)
	}
	return values, nil
}

// decodeModelOutput turns the final dense layer into policy and value outputs.
func decodeModelOutput(values []float64) ModelOutput {
	var logits [Columns]float64
	copy(logits[:], values[:Columns])
	return ModelOutput{
		Policy: softmax(logits),
		Value:  math.Tanh(values[Columns]),
	}
}

// isSupportedActivation reports whether one activation name is understood.
func isSupportedActivation(name string) bool {
	switch name {
	case "", "linear", "relu", "tanh":
		return true
	default:
		return false
	}
}

// applyActivation evaluates one scalar activation function.
func applyActivation(value float64, activation string) float64 {
	switch activation {
	case "", "linear":
		return value
	case "relu":
		if value > 0 {
			return value
		}
		return 0
	case "tanh":
		return math.Tanh(value)
	default:
		return value
	}
}

// softmax normalizes policy logits into a probability distribution.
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
