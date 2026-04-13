package connect4

import (
	"context"
	"testing"
)

func TestBoardApplyAlternatesPlayers(t *testing.T) {
	board := NewBoard()

	first, err := board.Apply(0)
	if err != nil {
		t.Fatalf("Apply(0) error = %v", err)
	}
	if first.Player != PlayerOne {
		t.Fatalf("first move player = %v, want %v", first.Player, PlayerOne)
	}
	if board.NextPlayer() != PlayerTwo {
		t.Fatalf("next player = %v, want %v", board.NextPlayer(), PlayerTwo)
	}

	second, err := board.Apply(1)
	if err != nil {
		t.Fatalf("Apply(1) error = %v", err)
	}
	if second.Player != PlayerTwo {
		t.Fatalf("second move player = %v, want %v", second.Player, PlayerTwo)
	}
}

func TestBoardDetectsVerticalWin(t *testing.T) {
	board := NewBoard()
	sequence := []int{0, 1, 0, 1, 0, 1, 0}
	for _, column := range sequence {
		if _, err := board.Apply(column); err != nil {
			t.Fatalf("Apply(%d) error = %v", column, err)
		}
	}

	if board.Result().Status != StatusWon {
		t.Fatalf("status = %v, want %v", board.Result().Status, StatusWon)
	}
	if board.Winner() != PlayerOne {
		t.Fatalf("winner = %v, want %v", board.Winner(), PlayerOne)
	}
}

func TestTransitionRewardFromPlayerPerspective(t *testing.T) {
	board := NewBoard()
	sequence := []int{0, 1, 0, 1, 0, 1}
	for _, column := range sequence {
		if _, err := board.Apply(column); err != nil {
			t.Fatalf("Apply(%d) error = %v", column, err)
		}
	}

	transition, err := BuildTransition(board, 0)
	if err != nil {
		t.Fatalf("BuildTransition(board, 0) error = %v", err)
	}

	if !transition.Done {
		t.Fatalf("Done = false, want true")
	}
	if transition.Reward != 1 {
		t.Fatalf("Reward = %v, want 1", transition.Reward)
	}
}

func TestPolicyAgentChoosesBestLegalMove(t *testing.T) {
	board := NewBoard()
	for row := 0; row < Rows; row++ {
		if row%2 == 0 {
			board.grid[row][0] = PlayerOne
		} else {
			board.grid[row][0] = PlayerTwo
		}
	}
	board.heights[0] = Rows

	agent := PolicyAgent{
		Evaluator: evaluatorFunc(func(ctx context.Context, position PositionView, perspective Player) (PolicyEvaluation, error) {
			return PolicyEvaluation{
				Policy: [Columns]float64{100, 1, 2, 3, 4, 5, 6},
			}, nil
		}),
	}

	column, err := agent.SelectMove(context.Background(), NewGameView(board))
	if err != nil {
		t.Fatalf("SelectMove error = %v", err)
	}
	if column != 6 {
		t.Fatalf("column = %d, want 6", column)
	}
}

func TestPlaneEncoderUsesPositionView(t *testing.T) {
	position := fakePositionView{
		next: PlayerTwo,
		mask: [Columns]bool{true, false, true, false, true, false, true},
		cells: map[[2]int]Player{
			{0, 0}: PlayerOne,
			{0, 1}: PlayerTwo,
			{1, 0}: PlayerOne,
		},
	}

	encoded := (PlaneEncoder{}).Encode(position, PlayerOne)
	if len(encoded.Data) != 3*Rows*Columns {
		t.Fatalf("encoded data length = %d, want %d", len(encoded.Data), 3*Rows*Columns)
	}
	if encoded.Shape[0] != 3 || encoded.Shape[1] != Rows || encoded.Shape[2] != Columns {
		t.Fatalf("unexpected shape = %v", encoded.Shape)
	}
}

type evaluatorFunc func(ctx context.Context, position PositionView, perspective Player) (PolicyEvaluation, error)

func (fn evaluatorFunc) Evaluate(ctx context.Context, position PositionView, perspective Player) (PolicyEvaluation, error) {
	return fn(ctx, position, perspective)
}

type fakePositionView struct {
	next   Player
	moves  int
	result Result
	mask   [Columns]bool
	cells  map[[2]int]Player
}

func (f fakePositionView) At(row, column int) Player {
	if cell, ok := f.cells[[2]int{row, column}]; ok {
		return cell
	}
	return NoPlayer
}

func (f fakePositionView) NextPlayer() Player {
	return f.next
}

func (f fakePositionView) MoveCount() int {
	return f.moves
}

func (f fakePositionView) Result() Result {
	return f.result
}

func (f fakePositionView) IsTerminal() bool {
	return f.result.Terminal()
}

func (f fakePositionView) LegalMoveMask() [Columns]bool {
	return f.mask
}
