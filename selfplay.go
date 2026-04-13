package main

import (
	"context"
	"math/rand"
)

type TrainingSample struct {
	State        EncodedState     `json:"state"`
	PolicyTarget [Columns]float64 `json:"policy_target"`
	Outcome      float64          `json:"outcome"`
	Player       Player           `json:"player"`
}

type Episode struct {
	Samples []TrainingSample
	Result  Result
}

type SelfPlayConfig struct {
	Games  int
	Search SearchConfig
}

func defaultSelfPlayConfig() SelfPlayConfig {
	search := defaultSearchConfig()
	search.EnableRootNoise = true
	return SelfPlayConfig{
		Games:  1,
		Search: search,
	}
}

func (c SelfPlayConfig) normalized() SelfPlayConfig {
	out := c
	if out.Games <= 0 {
		out.Games = 1
	}
	out.Search = out.Search.normalized()
	out.Search.EnableRootNoise = true
	return out
}

func playSelfGame(ctx context.Context, model *DenseModel, config SelfPlayConfig) (Episode, error) {
	config = config.normalized()
	board := NewBoard()
	samples := make([]TrainingSample, 0, Rows*Columns)

	for !board.IsTerminal() {
		if err := ctx.Err(); err != nil {
			return Episode{}, err
		}
		result, err := searchPosition(ctx, board, model, config.Search)
		if err != nil {
			return Episode{}, err
		}

		player := board.NextPlayer()
		samples = append(samples, TrainingSample{
			State:        encodeBoard(board, player),
			PolicyTarget: result.Policy,
			Player:       player,
		})

		stochastic := board.MoveCount() < config.Search.StochasticUntilPly
		action, err := chooseAction(result.Policy, board.LegalMoveMask(), config.Search.Random, stochastic)
		if err != nil {
			return Episode{}, err
		}
		next, _, err := board.WithMove(action)
		if err != nil {
			return Episode{}, err
		}
		board = next
	}

	for i := range samples {
		samples[i].Outcome = outcomeValue(samples[i].Player, board.Result())
	}

	return Episode{
		Samples: samples,
		Result:  board.Result(),
	}, nil
}

func generateSelfPlay(ctx context.Context, model *DenseModel, config SelfPlayConfig) ([]TrainingSample, error) {
	config = config.normalized()
	all := make([]TrainingSample, 0, config.Games*Rows*Columns)
	baseSeed := int64(1)
	if config.Search.Random != nil {
		baseSeed = config.Search.Random.Int63()
	}
	for game := 0; game < config.Games; game++ {
		gameConfig := config
		gameConfig.Search.Random = rand.New(rand.NewSource(baseSeed + int64(game)))
		episode, err := playSelfGame(ctx, model, gameConfig)
		if err != nil {
			return nil, err
		}
		all = append(all, episode.Samples...)
	}
	return all, nil
}
