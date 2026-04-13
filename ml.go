package connect4

import "context"

type Transition struct {
	Player    Player
	Action    int
	State     PositionView
	NextState PositionView
	Result    Result
	Reward    float64
	Done      bool
}

func BuildTransition(state Board, action int) (Transition, error) {
	if !state.CanPlay(action) {
		if action < 0 || action >= Columns {
			return Transition{}, ErrInvalidColumn
		}
		if state.IsTerminal() {
			return Transition{}, ErrGameFinished
		}
		return Transition{}, ErrIllegalMove
	}

	next, move, err := state.WithMove(action)
	if err != nil {
		return Transition{}, err
	}

	return Transition{
		Player:    move.Player,
		Action:    action,
		State:     state,
		NextState: next,
		Result:    next.Result(),
		Done:      next.IsTerminal(),
		Reward:    OutcomeReward(move.Player, next.Result()),
	}, nil
}

type EncodedState struct {
	Shape []int
	Data  []float32
}

type StateEncoder interface {
	Encode(position PositionView, perspective Player) EncodedState
}

type PlaneEncoder struct{}

func (PlaneEncoder) Encode(position PositionView, perspective Player) EncodedState {
	if !perspective.Valid() {
		perspective = position.NextPlayer()
	}

	data := make([]float32, 0, Rows*Columns*3)
	opponent := perspective.Opponent()

	for plane := 0; plane < 3; plane++ {
		for row := Rows - 1; row >= 0; row-- {
			for column := 0; column < Columns; column++ {
				cell := position.At(row, column)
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
					if position.NextPlayer() == perspective {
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

type PolicyEvaluation struct {
	Policy [Columns]float64
	Value  float64
}

type PolicyEvaluator interface {
	Evaluate(ctx context.Context, position PositionView, perspective Player) (PolicyEvaluation, error)
}

type PolicyAgent struct {
	Evaluator PolicyEvaluator
}

func (a PolicyAgent) SelectMove(ctx context.Context, view GameView) (int, error) {
	if a.Evaluator == nil {
		return 0, ErrNoAgent
	}

	evaluation, err := a.Evaluator.Evaluate(ctx, view.Position, view.Player)
	if err != nil {
		return 0, err
	}

	mask := view.Position.LegalMoveMask()
	bestColumn := -1
	bestScore := -1.0e308
	for column, score := range evaluation.Policy {
		if !mask[column] {
			continue
		}
		if bestColumn == -1 || score > bestScore {
			bestColumn = column
			bestScore = score
		}
	}

	if bestColumn == -1 {
		return 0, ErrNoLegalMoves
	}

	return bestColumn, nil
}

func OutcomeReward(perspective Player, result Result) float64 {
	switch result.Status {
	case StatusWon:
		if result.Winner == perspective {
			return 1
		}
		if result.Winner == NoPlayer {
			return 0
		}
		return -1
	case StatusDraw:
		return 0
	default:
		return 0
	}
}
