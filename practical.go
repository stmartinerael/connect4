package connect4

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"math/rand"
	"strconv"
	"strings"
)

type UniformPolicyEvaluator struct{}

func (UniformPolicyEvaluator) Evaluate(ctx context.Context, position PositionView, perspective Player) (PolicyEvaluation, error) {
	if err := ctx.Err(); err != nil {
		return PolicyEvaluation{}, err
	}

	mask := position.LegalMoveMask()
	var policy [Columns]float64
	legalCount := 0
	for column, legal := range mask {
		if legal {
			legalCount++
			policy[column] = 1
		}
	}
	if legalCount == 0 {
		return PolicyEvaluation{}, ErrNoLegalMoves
	}
	for column := range policy {
		policy[column] /= float64(legalCount)
	}
	return PolicyEvaluation{Policy: policy}, nil
}

type RandomAgent struct {
	Random *rand.Rand
}

func (a RandomAgent) SelectMove(ctx context.Context, view GameView) (int, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	moves := make([]int, 0, Columns)
	for column, legal := range view.Position.LegalMoveMask() {
		if legal {
			moves = append(moves, column)
		}
	}
	if len(moves) == 0 {
		return 0, ErrNoLegalMoves
	}

	rng := a.Random
	if rng == nil {
		rng = rand.New(rand.NewSource(1))
	}
	return moves[rng.Intn(len(moves))], nil
}

type HumanAgent struct {
	reader *bufio.Reader
	writer io.Writer
	prompt string
}

func NewHumanAgent(input io.Reader, output io.Writer) *HumanAgent {
	return &HumanAgent{
		reader: bufio.NewReader(input),
		writer: output,
		prompt: "choose column (0-6): ",
	}
}

func (a *HumanAgent) SelectMove(ctx context.Context, view GameView) (int, error) {
	if a == nil || a.reader == nil {
		return 0, ErrNoAgent
	}

	for {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		if a.writer != nil {
			if _, err := io.WriteString(a.writer, a.prompt); err != nil {
				return 0, err
			}
		}

		line, err := a.reader.ReadString('\n')
		if err != nil && len(line) == 0 {
			return 0, err
		}

		column, parseErr := strconv.Atoi(strings.TrimSpace(line))
		if parseErr != nil {
			if a.writer != nil {
				_, _ = io.WriteString(a.writer, "invalid column\n")
			}
			if err != nil {
				return 0, parseErr
			}
			continue
		}
		if column < 0 || column >= Columns || !view.Position.LegalMoveMask()[column] {
			if a.writer != nil {
				_, _ = io.WriteString(a.writer, fmt.Sprintf("column %d is not playable\n", column))
			}
			if err != nil {
				return 0, ErrIllegalMove
			}
			continue
		}
		return column, nil
	}
}
