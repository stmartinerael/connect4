package connect4

import (
	"bytes"
	"context"
	"math/rand"
	"strings"
	"testing"
)

func TestHumanAgentRetriesUntilPlayableMove(t *testing.T) {
	input := strings.NewReader("bad\n9\n3\n")
	var output bytes.Buffer
	agent := NewHumanAgent(input, &output)

	move, err := agent.SelectMove(context.Background(), NewGameView(NewBoard()))
	if err != nil {
		t.Fatalf("SelectMove error = %v", err)
	}
	if move != 3 {
		t.Fatalf("move = %d, want 3", move)
	}
	if !strings.Contains(output.String(), "invalid column") {
		t.Fatalf("expected invalid-column prompt in output, got %q", output.String())
	}
}

func TestTrainingSamplesRoundTrip(t *testing.T) {
	samples := []TrainingSample{
		{
			State:        PlaneEncoder{}.Encode(NewBoard(), PlayerOne),
			PolicyTarget: [Columns]float64{1, 0, 0, 0, 0, 0, 0},
			Outcome:      1,
			Player:       PlayerOne,
		},
		{
			State:        PlaneEncoder{}.Encode(NewBoard(), PlayerTwo),
			PolicyTarget: [Columns]float64{0, 1, 0, 0, 0, 0, 0},
			Outcome:      -1,
			Player:       PlayerTwo,
		},
	}

	var buffer bytes.Buffer
	if err := WriteTrainingSamples(&buffer, samples); err != nil {
		t.Fatalf("WriteTrainingSamples error = %v", err)
	}

	roundTrip, err := ReadTrainingSamples(bytes.NewReader(buffer.Bytes()))
	if err != nil {
		t.Fatalf("ReadTrainingSamples error = %v", err)
	}
	if len(roundTrip) != len(samples) {
		t.Fatalf("len(roundTrip) = %d, want %d", len(roundTrip), len(samples))
	}
	if roundTrip[0].Outcome != samples[0].Outcome || roundTrip[1].Player != samples[1].Player {
		t.Fatalf("round-trip mismatch: %#v", roundTrip)
	}
}

func TestDenseTrainerImprovesTargetedOutput(t *testing.T) {
	encoded := PlaneEncoder{}.Encode(NewBoard(), PlayerOne)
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

	trainer := &DenseTrainer{
		Model:        model,
		LearningRate: 0.25,
		Random:       rand.New(rand.NewSource(1)),
	}
	sample := TrainingSample{
		State:        encoded,
		PolicyTarget: [Columns]float64{0, 0, 0, 1, 0, 0, 0},
		Outcome:      1,
		Player:       PlayerOne,
	}
	if err := trainer.Train(context.Background(), []TrainingSample{sample}); err != nil {
		t.Fatalf("Train error = %v", err)
	}

	after, err := model.Predict(encoded)
	if err != nil {
		t.Fatalf("Predict error = %v", err)
	}
	if after.Policy[3] <= before.Policy[3] {
		t.Fatalf("policy[3] did not improve: before=%v after=%v", before.Policy[3], after.Policy[3])
	}
	if after.Value <= before.Value {
		t.Fatalf("value did not improve: before=%v after=%v", before.Value, after.Value)
	}
}
