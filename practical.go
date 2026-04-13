package main

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"math/rand"
	"strconv"
	"strings"
)

// Controller is one concrete way to choose moves during play, search, or evaluation.
type Controller struct {
	Kind   string
	Model  *DenseModel
	Search SearchConfig
	Random *rand.Rand
	Input  *bufio.Reader
	Output io.Writer
}

// SelectMove routes to the controller's concrete move-selection strategy.
func (c *Controller) SelectMove(ctx context.Context, board Board) (int, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}

	switch c.Kind {
	case "human":
		return c.selectHumanMove(ctx, board)
	case "random":
		return c.selectRandomMove(board)
	case "model":
		return c.selectModelMove(board)
	case "mcts":
		result, err := searchPosition(ctx, board, c.Model, c.Search, nil, "")
		if err != nil {
			return 0, err
		}
		return chooseAction(result.Policy, board.LegalMoveMask(), c.random(), false)
	default:
		return 0, fmt.Errorf("unknown controller %q", c.Kind)
	}
}

// selectMoveWithProgress runs the controller while attaching search progress when relevant.
func selectMoveWithProgress(ctx context.Context, controller *Controller, board Board, progress *Progress, progressLabel string) (int, error) {
	if controller == nil {
		return 0, ErrNoAgent
	}
	if controller.Kind != "mcts" {
		return controller.SelectMove(ctx, board)
	}
	result, err := searchPosition(ctx, board, controller.Model, controller.Search, progress, progressLabel)
	if err != nil {
		return 0, err
	}
	return chooseAction(result.Policy, board.LegalMoveMask(), controller.random(), false)
}

// selectHumanMove reads moves from stdin until it gets a legal column.
func (c *Controller) selectHumanMove(ctx context.Context, board Board) (int, error) {
	if c.Input == nil {
		return 0, ErrNoAgent
	}

	for {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		if c.Output != nil {
			_, _ = io.WriteString(c.Output, "choose column (0-6): ")
		}

		line, err := c.Input.ReadString('\n')
		if err != nil && len(line) == 0 {
			return 0, err
		}

		column, parseErr := strconv.Atoi(strings.TrimSpace(line))
		if parseErr != nil {
			if c.Output != nil {
				_, _ = io.WriteString(c.Output, "invalid column\n")
			}
			if err != nil {
				return 0, parseErr
			}
			continue
		}
		if !board.CanPlay(column) {
			if c.Output != nil {
				_, _ = io.WriteString(c.Output, fmt.Sprintf("column %d is not playable\n", column))
			}
			if err != nil {
				return 0, ErrIllegalMove
			}
			continue
		}
		return column, nil
	}
}

// selectRandomMove chooses uniformly from the currently legal moves.
func (c *Controller) selectRandomMove(board Board) (int, error) {
	moves := board.LegalMoves()
	if len(moves) == 0 {
		return 0, ErrNoLegalMoves
	}
	rng := c.random()
	return moves[rng.Intn(len(moves))], nil
}

// selectModelMove uses the model policy directly without tree search.
func (c *Controller) selectModelMove(board Board) (int, error) {
	prediction, err := predictBoard(c.Model, board, board.NextPlayer())
	if err != nil {
		return 0, err
	}
	return chooseAction(prediction.Policy, board.LegalMoveMask(), c.random(), false)
}

// random returns the controller RNG, creating a deterministic default if needed.
func (c *Controller) random() *rand.Rand {
	if c.Random == nil {
		c.Random = rand.New(rand.NewSource(1))
	}
	return c.Random
}

// playGame runs a full game between two controllers.
func playGame(ctx context.Context, one *Controller, two *Controller) (Board, error) {
	board := NewBoard()
	for !board.IsTerminal() {
		var controller *Controller
		if board.NextPlayer() == PlayerOne {
			controller = one
		} else {
			controller = two
		}
		if controller == nil {
			return Board{}, ErrNoAgent
		}

		move, err := controller.SelectMove(ctx, board)
		if err != nil {
			return Board{}, err
		}
		next, _, err := board.WithMove(move)
		if err != nil {
			return Board{}, err
		}
		board = next
	}
	return board, nil
}
