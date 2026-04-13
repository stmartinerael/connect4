package connect4

import "fmt"

const (
	Rows     = 6
	Columns  = 7
	ConnectN = 4
)

type Player int8

const (
	NoPlayer Player = iota
	PlayerOne
	PlayerTwo
)

func (p Player) Valid() bool {
	return p == PlayerOne || p == PlayerTwo
}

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

func (p Player) String() string {
	switch p {
	case PlayerOne:
		return "player_one"
	case PlayerTwo:
		return "player_two"
	default:
		return "none"
	}
}

type Status int8

const (
	StatusInProgress Status = iota
	StatusDraw
	StatusWon
)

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

type Move struct {
	Player Player
	Column int
	Row    int
	Ply    int
}

type Result struct {
	Status Status
	Winner Player
}

func (r Result) Terminal() bool {
	return r.Status != StatusInProgress
}
