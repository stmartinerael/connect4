package connect4

import (
	"context"
	"errors"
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

func TestBoardDetectsHorizontalWin(t *testing.T) {
	board := NewBoard()
	sequence := []int{0, 0, 1, 1, 2, 2, 3}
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

func TestBoardDetectsDiagonalWin(t *testing.T) {
	board := NewBoard()
	sequence := []int{0, 1, 1, 2, 4, 2, 2, 3, 5, 3, 6, 3, 3}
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

func TestBoardQueries(t *testing.T) {
	board := NewBoard()

	if board.MoveCount() != 0 {
		t.Fatalf("MoveCount = %d, want 0", board.MoveCount())
	}
	if !board.InProgress() {
		t.Fatalf("InProgress = false, want true")
	}
	if _, ok := board.LastMove(); ok {
		t.Fatalf("LastMove ok = true, want false")
	}
	if board.At(-1, 0) != NoPlayer || board.At(0, Columns) != NoPlayer {
		t.Fatalf("At out of bounds should return NoPlayer")
	}
	if board.ColumnHeight(-1) != 0 || board.ColumnHeight(Columns) != 0 {
		t.Fatalf("ColumnHeight out of bounds should return 0")
	}

	legal := board.LegalMoves()
	if len(legal) != Columns {
		t.Fatalf("LegalMoves length = %d, want %d", len(legal), Columns)
	}

	move, err := board.Apply(3)
	if err != nil {
		t.Fatalf("Apply(3) error = %v", err)
	}
	last, ok := board.LastMove()
	if !ok {
		t.Fatalf("LastMove ok = false, want true")
	}
	if last != move {
		t.Fatalf("LastMove = %+v, want %+v", last, move)
	}
	if board.MoveCount() != 1 {
		t.Fatalf("MoveCount = %d, want 1", board.MoveCount())
	}
	if board.At(0, 3) != PlayerOne {
		t.Fatalf("At(0,3) = %v, want %v", board.At(0, 3), PlayerOne)
	}
	if board.ColumnHeight(3) != 1 {
		t.Fatalf("ColumnHeight(3) = %d, want 1", board.ColumnHeight(3))
	}
}

func TestBoardCanPlayAndApplyErrors(t *testing.T) {
	board := NewBoard()
	if board.CanPlay(-1) || board.CanPlay(Columns) {
		t.Fatalf("CanPlay should reject invalid columns")
	}
	if _, err := board.Apply(-1); !errors.Is(err, ErrInvalidColumn) {
		t.Fatalf("Apply(-1) error = %v, want %v", err, ErrInvalidColumn)
	}
	if _, err := board.Apply(Columns); !errors.Is(err, ErrInvalidColumn) {
		t.Fatalf("Apply(Columns) error = %v, want %v", err, ErrInvalidColumn)
	}

	full := newFullColumnBoard(0)
	if full.CanPlay(0) {
		t.Fatalf("CanPlay(0) = true, want false for full column")
	}
	if _, err := full.Apply(0); !errors.Is(err, ErrColumnFull) {
		t.Fatalf("Apply(0) on full column error = %v, want %v", err, ErrColumnFull)
	}

	terminal := NewBoard()
	terminal.result = Result{Status: StatusDraw}
	if terminal.CanPlay(0) {
		t.Fatalf("CanPlay(0) = true, want false for terminal board")
	}
	if _, err := terminal.Apply(0); !errors.Is(err, ErrGameFinished) {
		t.Fatalf("Apply(0) on terminal board error = %v, want %v", err, ErrGameFinished)
	}
}

func TestBoardDetectsDrawOnFinalMove(t *testing.T) {
	board := newAlmostDrawBoard()

	move, err := board.Apply(6)
	if err != nil {
		t.Fatalf("Apply(6) error = %v", err)
	}
	if move.Row != Rows-1 {
		t.Fatalf("move row = %d, want %d", move.Row, Rows-1)
	}
	if board.Result().Status != StatusDraw {
		t.Fatalf("status = %v, want %v", board.Result().Status, StatusDraw)
	}
	if board.Winner() != NoPlayer {
		t.Fatalf("winner = %v, want %v", board.Winner(), NoPlayer)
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

func TestBuildTransitionErrors(t *testing.T) {
	board := NewBoard()
	if _, err := BuildTransition(board, -1); !errors.Is(err, ErrInvalidColumn) {
		t.Fatalf("BuildTransition(board, -1) error = %v, want %v", err, ErrInvalidColumn)
	}

	full := newFullColumnBoard(0)
	if _, err := BuildTransition(full, 0); !errors.Is(err, ErrIllegalMove) {
		t.Fatalf("BuildTransition(full, 0) error = %v, want %v", err, ErrIllegalMove)
	}

	terminal := NewBoard()
	terminal.result = Result{Status: StatusWon, Winner: PlayerOne}
	if _, err := BuildTransition(terminal, 0); !errors.Is(err, ErrGameFinished) {
		t.Fatalf("BuildTransition(terminal, 0) error = %v, want %v", err, ErrGameFinished)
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

func TestPolicyAgentErrors(t *testing.T) {
	view := GameView{
		Position: fakePositionView{mask: [Columns]bool{}},
		Player:   PlayerOne,
	}

	if _, err := (PolicyAgent{}).SelectMove(context.Background(), view); !errors.Is(err, ErrNoAgent) {
		t.Fatalf("nil evaluator error = %v, want %v", err, ErrNoAgent)
	}

	boom := errors.New("boom")
	agent := PolicyAgent{
		Evaluator: evaluatorFunc(func(ctx context.Context, position PositionView, perspective Player) (PolicyEvaluation, error) {
			return PolicyEvaluation{}, boom
		}),
	}
	if _, err := agent.SelectMove(context.Background(), view); !errors.Is(err, boom) {
		t.Fatalf("evaluator error = %v, want %v", err, boom)
	}

	noMovesAgent := PolicyAgent{
		Evaluator: evaluatorFunc(func(ctx context.Context, position PositionView, perspective Player) (PolicyEvaluation, error) {
			return PolicyEvaluation{}, nil
		}),
	}
	if _, err := noMovesAgent.SelectMove(context.Background(), view); !errors.Is(err, ErrNoLegalMoves) {
		t.Fatalf("no legal moves error = %v, want %v", err, ErrNoLegalMoves)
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

func TestOutcomeReward(t *testing.T) {
	tests := []struct {
		name        string
		perspective Player
		result      Result
		want        float64
	}{
		{"win", PlayerOne, Result{Status: StatusWon, Winner: PlayerOne}, 1},
		{"loss", PlayerOne, Result{Status: StatusWon, Winner: PlayerTwo}, -1},
		{"draw", PlayerOne, Result{Status: StatusDraw}, 0},
		{"in_progress", PlayerOne, Result{Status: StatusInProgress}, 0},
	}

	for _, test := range tests {
		if got := OutcomeReward(test.perspective, test.result); got != test.want {
			t.Fatalf("%s: OutcomeReward(...) = %v, want %v", test.name, got, test.want)
		}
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

func newFullColumnBoard(column int) Board {
	board := NewBoard()
	for row := 0; row < Rows; row++ {
		if row%2 == 0 {
			board.grid[row][column] = PlayerOne
		} else {
			board.grid[row][column] = PlayerTwo
		}
	}
	board.heights[column] = Rows
	return board
}

func newAlmostDrawBoard() Board {
	board := NewBoard()
	pattern := [Rows][Columns]Player{
		{PlayerOne, PlayerOne, PlayerTwo, PlayerTwo, PlayerOne, PlayerOne, PlayerTwo},
		{PlayerTwo, PlayerTwo, PlayerOne, PlayerOne, PlayerTwo, PlayerTwo, PlayerOne},
		{PlayerOne, PlayerOne, PlayerTwo, PlayerTwo, PlayerOne, PlayerOne, PlayerTwo},
		{PlayerTwo, PlayerTwo, PlayerOne, PlayerOne, PlayerTwo, PlayerTwo, PlayerOne},
		{PlayerOne, PlayerOne, PlayerTwo, PlayerTwo, PlayerOne, PlayerOne, PlayerTwo},
		{PlayerTwo, PlayerTwo, PlayerOne, PlayerOne, PlayerTwo, PlayerTwo, NoPlayer},
	}
	board.grid = pattern
	board.heights = [Columns]int{Rows, Rows, Rows, Rows, Rows, Rows, Rows - 1}
	board.next = PlayerOne
	board.ply = Rows*Columns - 1
	return board
}
