package main

import "fmt"

const (
	// Rows, Columns, and ConnectN define the standard Connect Four geometry.
	Rows     = 6
	Columns  = 7
	ConnectN = 4
)

// Player identifies one side of the game.
type Player int8

const (
	NoPlayer Player = iota
	PlayerOne
	PlayerTwo
)

// Valid reports whether the player is one of the two real players.
func (p Player) Valid() bool {
	return p == PlayerOne || p == PlayerTwo
}

// Opponent returns the opposing player or NoPlayer for invalid input.
func (p Player) Opponent() Player {
	switch p {
	case PlayerOne:
		return PlayerTwo
	case PlayerTwo:
		return PlayerOne
	default:
		return NoPlayer
	}
}

// String returns the public CLI label for the player.
func (p Player) String() string {
	switch p {
	case PlayerOne:
		return "player1"
	case PlayerTwo:
		return "player2"
	default:
		return "none"
	}
}

// Status describes the overall game state.
type Status int8

const (
	StatusInProgress Status = iota
	StatusDraw
	StatusWon
)

// String returns a stable text label for the status.
func (s Status) String() string {
	switch s {
	case StatusInProgress:
		return "in_progress"
	case StatusDraw:
		return "draw"
	case StatusWon:
		return "won"
	default:
		return fmt.Sprintf("status(%d)", s)
	}
}

// Move records one applied action.
type Move struct {
	Player Player
	Column int
	Row    int
	Ply    int
}

// Result stores the terminal status and winner, if any.
type Result struct {
	Status Status
	Winner Player
}

// Terminal reports whether the result is final.
func (r Result) Terminal() bool {
	return r.Status != StatusInProgress
}
