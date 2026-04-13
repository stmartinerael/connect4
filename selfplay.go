package connect4

import "context"

type TrainingSample struct {
	State        EncodedState
	PolicyTarget [Columns]float64
	Outcome      float64
	Player       Player
}

type Episode struct {
	Samples []TrainingSample
	Result  Result
}

type SelfPlayConfig struct {
	Games              int
	StochasticUntilPly int
}

func DefaultSelfPlayConfig() SelfPlayConfig {
	return SelfPlayConfig{
		Games:              1,
		StochasticUntilPly: 10,
	}
}

func (c SelfPlayConfig) normalized() SelfPlayConfig {
	out := c
	if out.Games <= 0 {
		out.Games = 1
	}
	if out.StochasticUntilPly < 0 {
		out.StochasticUntilPly = 10
	}
	return out
}

type SelfPlayRunner struct {
	Agent   *MCTSAgent
	Encoder StateEncoder
	Config  SelfPlayConfig
}

func (r *SelfPlayRunner) PlayEpisode(ctx context.Context) (Episode, error) {
	if r.Agent == nil || r.Agent.Evaluator == nil {
		return Episode{}, ErrNoAgent
	}
	encoder := r.Encoder
	if encoder == nil {
		encoder = PlaneEncoder{}
	}
	config := r.Config.normalized()

	board := NewBoard()
	pending := make([]TrainingSample, 0, Rows*Columns)

	for !board.IsTerminal() {
		if err := ctx.Err(); err != nil {
			return Episode{}, err
		}
		search, err := r.Agent.Search(ctx, board)
		if err != nil {
			return Episode{}, err
		}
		player := board.NextPlayer()
		pending = append(pending, TrainingSample{
			State:        encoder.Encode(board, player),
			PolicyTarget: search.Policy,
			Player:       player,
		})

		stochastic := board.MoveCount() < config.StochasticUntilPly
		action, err := samplePolicy(search.Policy, board.LegalMoveMask(), r.Agent.Config.normalized().Random, stochastic)
		if err != nil {
			return Episode{}, err
		}
		next, _, err := board.WithMove(action)
		if err != nil {
			return Episode{}, err
		}
		board = next
	}

	for i := range pending {
		pending[i].Outcome = OutcomeReward(pending[i].Player, board.Result())
	}

	return Episode{
		Samples: pending,
		Result:  board.Result(),
	}, nil
}
