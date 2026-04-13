package main

import (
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

func TestBoardDetectsWinsAndDraw(t *testing.T) {
	tests := []struct {
		name     string
		sequence []int
		status   Status
		winner   Player
	}{
		{name: "vertical", sequence: []int{0, 1, 0, 1, 0, 1, 0}, status: StatusWon, winner: PlayerOne},
		{name: "horizontal", sequence: []int{0, 0, 1, 1, 2, 2, 3}, status: StatusWon, winner: PlayerOne},
		{name: "diagonal", sequence: []int{0, 1, 1, 2, 4, 2, 2, 3, 5, 3, 6, 3, 3}, status: StatusWon, winner: PlayerOne},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			board := NewBoard()
			for _, column := range tc.sequence {
				if _, err := board.Apply(column); err != nil {
					t.Fatalf("Apply(%d) error = %v", column, err)
				}
			}
			if board.Result().Status != tc.status || board.Winner() != tc.winner {
				t.Fatalf("result = %+v, want status=%v winner=%v", board.Result(), tc.status, tc.winner)
			}
		})
	}

	draw := newAlmostDrawBoard()
	if _, err := draw.Apply(6); err != nil {
		t.Fatalf("Apply(6) error = %v", err)
	}
	if draw.Result().Status != StatusDraw {
		t.Fatalf("draw status = %v, want %v", draw.Result().Status, StatusDraw)
	}
}

func TestBoardErrorsAndQueries(t *testing.T) {
	board := NewBoard()
	if board.MoveCount() != 0 || !board.InProgress() {
		t.Fatalf("unexpected initial state: moves=%d in_progress=%v", board.MoveCount(), board.InProgress())
	}
	if board.At(-1, 0) != NoPlayer || board.ColumnHeight(Columns) != 0 {
		t.Fatalf("out-of-range queries should be safe")
	}
	if _, err := board.Apply(-1); !errors.Is(err, ErrInvalidColumn) {
		t.Fatalf("Apply(-1) error = %v, want %v", err, ErrInvalidColumn)
	}

	full := newFullColumnBoard(0)
	if _, err := full.Apply(0); !errors.Is(err, ErrColumnFull) {
		t.Fatalf("Apply(full) error = %v, want %v", err, ErrColumnFull)
	}

	terminal := NewBoard()
	terminal.result = Result{Status: StatusWon, Winner: PlayerOne}
	if _, err := terminal.Apply(0); !errors.Is(err, ErrGameFinished) {
		t.Fatalf("Apply(terminal) error = %v, want %v", err, ErrGameFinished)
	}
}

func TestTypeHelpers(t *testing.T) {
	if PlayerOne.Opponent() != PlayerTwo || PlayerTwo.Opponent() != PlayerOne {
		t.Fatalf("unexpected opponent mapping")
	}
	if Player(99).Opponent() != NoPlayer {
		t.Fatalf("invalid player opponent should be none")
	}
	if PlayerOne.String() != "player_one" || StatusDraw.String() != "draw" {
		t.Fatalf("unexpected string helpers")
	}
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
	board.ply = Rows
	return board
}

func newAlmostDrawBoard() Board {
	layout := [Rows][Columns]Player{
		{PlayerOne, PlayerOne, PlayerTwo, PlayerTwo, PlayerOne, PlayerOne, PlayerTwo},
		{PlayerTwo, PlayerTwo, PlayerOne, PlayerOne, PlayerTwo, PlayerTwo, PlayerOne},
		{PlayerOne, PlayerOne, PlayerTwo, PlayerTwo, PlayerOne, PlayerOne, PlayerTwo},
		{PlayerTwo, PlayerTwo, PlayerOne, PlayerOne, PlayerTwo, PlayerTwo, PlayerOne},
		{PlayerOne, PlayerOne, PlayerTwo, PlayerTwo, PlayerOne, PlayerOne, PlayerTwo},
		{PlayerTwo, PlayerTwo, PlayerOne, PlayerOne, PlayerTwo, PlayerTwo, NoPlayer},
	}

	board := NewBoard()
	board.next = PlayerOne
	for row := 0; row < Rows; row++ {
		for column := 0; column < Columns; column++ {
			cell := layout[row][column]
			board.grid[row][column] = cell
			if cell != NoPlayer {
				board.heights[column] = row + 1
				board.ply++
			}
		}
	}
	return board
}
