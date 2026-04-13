package connect4

import (
	"context"
	"errors"
	"testing"
)

func TestMCTSAgentSearchReturnsLegalPolicySupport(t *testing.T) {
	board := newFullColumnBoard(0)
	board.next = PlayerOne
	agent := &MCTSAgent{
		Evaluator: evaluatorFunc(func(ctx context.Context, position PositionView, perspective Player) (PolicyEvaluation, error) {
			return PolicyEvaluation{
				Policy: [Columns]float64{10, 1, 1, 1, 1, 1, 1},
				Value:  0.25,
			}, nil
		}),
		Config: MCTSConfig{Simulations: 16},
	}

	result, err := agent.Search(context.Background(), board)
	if err != nil {
		t.Fatalf("Search error = %v", err)
	}
	if result.Policy[0] != 0 {
		t.Fatalf("policy on illegal action = %v, want 0", result.Policy[0])
	}
	sum := 0.0
	for _, value := range result.Policy {
		sum += value
	}
	if sum < 0.999 || sum > 1.001 {
		t.Fatalf("policy sum = %v, want 1", sum)
	}
}

func TestMCTSAgentSearchOnTerminalBoardSkipsEvaluator(t *testing.T) {
	board := NewBoard()
	board.result = Result{Status: StatusWon, Winner: PlayerOne}

	called := false
	agent := &MCTSAgent{
		Evaluator: evaluatorFunc(func(ctx context.Context, position PositionView, perspective Player) (PolicyEvaluation, error) {
			called = true
			return PolicyEvaluation{}, nil
		}),
	}

	result, err := agent.Search(context.Background(), board)
	if err != nil {
		t.Fatalf("Search error = %v", err)
	}
	if called {
		t.Fatalf("evaluator should not be called for terminal board")
	}
	if result.Value != OutcomeReward(board.NextPlayer(), board.Result()) {
		t.Fatalf("terminal value = %v", result.Value)
	}
}

func TestMCTSNormalizesZeroAndIllegalPriors(t *testing.T) {
	mask := [Columns]bool{false, true, true, false, false, false, false}
	zero := normalizePolicy([Columns]float64{}, mask)
	if zero[1] != 0.5 || zero[2] != 0.5 {
		t.Fatalf("zero prior normalization = %v", zero)
	}

	illegalHeavy := normalizePolicy([Columns]float64{100, 1, 3}, mask)
	if illegalHeavy[0] != 0 {
		t.Fatalf("illegal action prior should be zero, got %v", illegalHeavy[0])
	}
	if illegalHeavy[1] != 0.25 || illegalHeavy[2] != 0.75 {
		t.Fatalf("legal prior normalization = %v", illegalHeavy)
	}
}

func TestMCTSAgentSelectMoveAndBoardReconstruction(t *testing.T) {
	position := fakePositionView{
		next: PlayerOne,
		mask: [Columns]bool{true, true, false, false, false, false, false},
		cells: map[[2]int]Player{
			{0, 0}: PlayerOne,
			{0, 1}: PlayerTwo,
		},
	}
	agent := &MCTSAgent{
		Evaluator: evaluatorFunc(func(ctx context.Context, p PositionView, perspective Player) (PolicyEvaluation, error) {
			return PolicyEvaluation{
				Policy: [Columns]float64{0.9, 0.1},
				Value:  0.5,
			}, nil
		}),
		Config: MCTSConfig{Simulations: 8, EnableRootNoise: false},
	}

	move, err := agent.SelectMove(context.Background(), GameView{Position: position, Player: PlayerOne})
	if err != nil {
		t.Fatalf("SelectMove error = %v", err)
	}
	if move != 0 {
		t.Fatalf("move = %d, want 0", move)
	}
}

func TestSelfPlayRunnerPlayEpisodeBackfillsOutcomes(t *testing.T) {
	agent := &MCTSAgent{
		Evaluator: evaluatorFunc(func(ctx context.Context, position PositionView, perspective Player) (PolicyEvaluation, error) {
			mask := position.LegalMoveMask()
			var policy [Columns]float64
			for column := 0; column < Columns; column++ {
				if mask[column] {
					policy[column] = 1
				}
			}
			return PolicyEvaluation{Policy: policy}, nil
		}),
		Config: MCTSConfig{
			Simulations:        4,
			EnableRootNoise:    false,
			StochasticUntilPly: 0,
		},
	}
	runner := &SelfPlayRunner{
		Agent:  agent,
		Config: SelfPlayConfig{StochasticUntilPly: 0},
	}

	episode, err := runner.PlayEpisode(context.Background())
	if err != nil {
		t.Fatalf("PlayEpisode error = %v", err)
	}
	if len(episode.Samples) == 0 {
		t.Fatalf("samples should not be empty")
	}
	for _, sample := range episode.Samples {
		want := OutcomeReward(sample.Player, episode.Result)
		if sample.Outcome != want {
			t.Fatalf("sample outcome = %v, want %v", sample.Outcome, want)
		}
	}
}

func TestReplayBufferRingAndSample(t *testing.T) {
	buffer := NewInMemoryReplayBuffer(2, nil)
	if _, err := buffer.Sample(1); !errors.Is(err, ErrReplayEmpty) {
		t.Fatalf("Sample on empty buffer error = %v, want %v", err, ErrReplayEmpty)
	}

	_ = buffer.Add([]TrainingSample{{Outcome: 1}, {Outcome: 0}, {Outcome: -1}})
	if buffer.Len() != 2 {
		t.Fatalf("Len = %d, want 2", buffer.Len())
	}

	samples, err := buffer.Sample(5)
	if err != nil {
		t.Fatalf("Sample error = %v", err)
	}
	if len(samples) != 2 {
		t.Fatalf("sample length = %d, want 2", len(samples))
	}
}

func TestTrainingLoopRunOrderAndEvaluatorSwap(t *testing.T) {
	initialEval := evaluatorFunc(func(ctx context.Context, position PositionView, perspective Player) (PolicyEvaluation, error) {
		mask := position.LegalMoveMask()
		var policy [Columns]float64
		for column := 0; column < Columns; column++ {
			if mask[column] {
				policy[column] = 1
			}
		}
		return PolicyEvaluation{Policy: policy}, nil
	})

	runner := &SelfPlayRunner{
		Agent: &MCTSAgent{
			Evaluator: initialEval,
			Config: MCTSConfig{
				Simulations:        2,
				EnableRootNoise:    false,
				StochasticUntilPly: 0,
			},
		},
		Config: SelfPlayConfig{Games: 1, StochasticUntilPly: 0},
	}
	replay := NewInMemoryReplayBuffer(32, nil)
	recorder := &recordingTrainer{}
	builder := &builderStub{
		evaluator: evaluatorFunc(func(ctx context.Context, position PositionView, perspective Player) (PolicyEvaluation, error) {
			return PolicyEvaluation{
				Policy: [Columns]float64{1},
				Value:  0.1,
			}, nil
		}),
	}

	loop := &TrainingLoop{
		Runner:          runner,
		Replay:          replay,
		Trainer:         recorder,
		EvaluatorSource: builder,
		Config: TrainingLoopConfig{
			Iterations:                1,
			SelfPlayGamesPerIteration: 1,
			TrainingBatchesPerRound:   1,
			BatchSize:                 4,
		},
	}

	if err := loop.Run(context.Background()); err != nil {
		t.Fatalf("Run error = %v", err)
	}
	if replay.Len() == 0 {
		t.Fatalf("replay should contain samples after self-play")
	}
	if recorder.calls != 1 {
		t.Fatalf("trainer calls = %d, want 1", recorder.calls)
	}
	evaluation, err := runner.Agent.Evaluator.Evaluate(context.Background(), NewBoard(), PlayerOne)
	if err != nil {
		t.Fatalf("swapped evaluator returned error: %v", err)
	}
	if evaluation.Value != 0.1 {
		t.Fatalf("swapped evaluator value = %v, want 0.1", evaluation.Value)
	}
}

func TestTrainingLoopCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	loop := &TrainingLoop{
		Runner: &SelfPlayRunner{
			Agent: &MCTSAgent{
				Evaluator: evaluatorFunc(func(ctx context.Context, position PositionView, perspective Player) (PolicyEvaluation, error) {
					return PolicyEvaluation{}, nil
				}),
			},
		},
		Replay:  NewInMemoryReplayBuffer(4, nil),
		Trainer: &recordingTrainer{},
		Config:  TrainingLoopConfig{Iterations: 1},
	}

	if err := loop.Run(ctx); !errors.Is(err, context.Canceled) {
		t.Fatalf("Run error = %v, want %v", err, context.Canceled)
	}
}

type recordingTrainer struct {
	calls int
}

func (t *recordingTrainer) Train(ctx context.Context, batch []TrainingSample) error {
	t.calls++
	if len(batch) == 0 {
		return ErrReplayEmpty
	}
	return nil
}

type builderStub struct {
	evaluator PolicyEvaluator
}

func (b *builderStub) Build(ctx context.Context) (PolicyEvaluator, error) {
	return b.evaluator, nil
}
