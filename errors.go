package main

import "errors"

// Package-wide errors keep command messages and tests consistent.
var (
	ErrGameFinished      = errors.New("connect4: game already finished")
	ErrInvalidColumn     = errors.New("connect4: invalid column")
	ErrColumnFull        = errors.New("connect4: column is full")
	ErrNoAgent           = errors.New("connect4: missing agent")
	ErrNoLegalMoves      = errors.New("connect4: no legal moves available")
	ErrIllegalMove       = errors.New("connect4: illegal move")
	ErrAgentCancelled    = errors.New("connect4: agent cancelled")
	ErrReplayEmpty       = errors.New("connect4: replay buffer is empty")
	ErrInvalidModel      = errors.New("connect4: invalid model")
	ErrInvalidInputShape = errors.New("connect4: invalid encoded input shape")
)
