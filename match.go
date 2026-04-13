package main

import (
	"context"
	"io"
	"math/rand"
)

// MatchSummary stores the win, draw, and score totals from one evaluation set.
type MatchSummary struct {
	Games       int     `json:"games"`
	Player1Wins int     `json:"player1_wins"`
	Player2Wins int     `json:"player2_wins"`
	Draws       int     `json:"draws"`
	ScoreRate   float64 `json:"score_rate"`
	NonDrawRate float64 `json:"non_draw_win_rate"`
}

// EvalConfig controls one controller-vs-controller evaluation run.
type EvalConfig struct {
	Player1Kind  string
	Player2Kind  string
	Player1Model *DenseModel
	Player2Model *DenseModel
	Games        int
	Search       SearchConfig
	Seed         int64
	Progress     *Progress
	Label        string
}

// evaluateMatchup runs one controller-vs-controller match set and summarizes the result.
func evaluateMatchup(ctx context.Context, config EvalConfig) (MatchSummary, error) {
	if config.Games <= 0 {
		config.Games = 1
	}
	config.Search = config.Search.normalized()
	config.Search.EnableRootNoise = false
	rng := rand.New(rand.NewSource(config.Seed))

	summary := MatchSummary{Games: config.Games}
	for index := 0; index < config.Games; index++ {
		if err := ctx.Err(); err != nil {
			return MatchSummary{}, err
		}
		if config.Progress != nil {
			label := "game"
			if config.Label != "" {
				label = config.Label + " game"
			}
			config.Progress.Maybef("%s %d/%d", label, index+1, config.Games)
		}

		player1, err := buildControllerWithModel(
			config.Player1Kind,
			config.Player1Model,
			config.Search.Simulations,
			nil,
			io.Discard,
			rand.New(rand.NewSource(rng.Int63())),
			config.Search,
		)
		if err != nil {
			return MatchSummary{}, err
		}
		player2, err := buildControllerWithModel(
			config.Player2Kind,
			config.Player2Model,
			config.Search.Simulations,
			nil,
			io.Discard,
			rand.New(rand.NewSource(rng.Int63())),
			config.Search,
		)
		if err != nil {
			return MatchSummary{}, err
		}

		board, err := playGame(ctx, player1, player2)
		if err != nil {
			return MatchSummary{}, err
		}
		switch board.Result().Status {
		case StatusDraw:
			summary.Draws++
		case StatusWon:
			if board.Winner() == PlayerOne {
				summary.Player1Wins++
			} else if board.Winner() == PlayerTwo {
				summary.Player2Wins++
			}
		}
		if config.Progress != nil {
			label := "score"
			if config.Label != "" {
				label = config.Label + " score"
			}
			config.Progress.Maybef(
				"%s player1=%d player2=%d draws=%d",
				label,
				summary.Player1Wins,
				summary.Player2Wins,
				summary.Draws,
			)
		}
	}

	summary.ScoreRate = summary.player1ScoreRate()
	summary.NonDrawRate = summary.player1NonDrawWinRate()
	return summary, nil
}

// player1ScoreRate returns the average points for player one with draws worth half a point.
func (m MatchSummary) player1ScoreRate() float64 {
	if m.Games <= 0 {
		return 0
	}
	return (float64(m.Player1Wins) + 0.5*float64(m.Draws)) / float64(m.Games)
}

// player1NonDrawWinRate returns the player-one win rate after removing draws.
func (m MatchSummary) player1NonDrawWinRate() float64 {
	decisive := m.Player1Wins + m.Player2Wins
	if decisive == 0 {
		return 0
	}
	return float64(m.Player1Wins) / float64(decisive)
}
