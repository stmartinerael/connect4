package main

import (
	"context"
	"math/rand"
)

// TrainingSample is one supervised learning sample from self-play.
type TrainingSample struct {
	State        EncodedState     `json:"state"`
	PolicyTarget [Columns]float64 `json:"policy_target"`
	Outcome      float64          `json:"outcome"`
	Player       Player           `json:"player"`
}

// Episode is one complete self-play game and the samples it produced.
type Episode struct {
	Samples []TrainingSample
	Result  Result
}

// SelfPlayConfig controls how replay data is generated.
type SelfPlayConfig struct {
	Games    int
	Search   SearchConfig
	Progress *Progress
}

// defaultSelfPlayConfig returns the default self-play settings.
func defaultSelfPlayConfig() SelfPlayConfig {
	search := defaultSearchConfig()
	search.EnableRootNoise = true
	return SelfPlayConfig{
		Games:  1,
		Search: search,
	}
}

// normalized fills in any missing self-play settings.
func (c SelfPlayConfig) normalized() SelfPlayConfig {
	out := c
	if out.Games <= 0 {
		out.Games = 1
	}
	out.Search = out.Search.normalized()
	return out
}

// playSelfGame plays one self-play game and labels each sample after the game ends.
func playSelfGame(ctx context.Context, model *DenseModel, config SelfPlayConfig) (Episode, error) {
	config = config.normalized()
	board := NewBoard()
	samples := make([]TrainingSample, 0, Rows*Columns)

	for !board.IsTerminal() {
		if err := ctx.Err(); err != nil {
			return Episode{}, err
		}
		if config.Progress != nil {
			config.Progress.Maybef("selfplay ply %d", board.MoveCount()+1)
		}
		result, err := searchPosition(ctx, board, model, config.Search, config.Progress, "selfplay-search")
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

// generateSelfPlay runs several self-play games and joins their samples.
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
		if config.Progress != nil {
			config.Progress.Maybef("game %d/%d cumulative_samples=%d", game+1, config.Games, len(all))
		}
	}
	return all, nil
}
