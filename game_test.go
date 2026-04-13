package connect4

import (
	"context"
	"errors"
	"testing"
)

func TestAgentFuncAdapter(t *testing.T) {
	called := false
	agent := AgentFunc(func(ctx context.Context, view GameView) (int, error) {
		called = true
		return 2, nil
	})

	move, err := agent.SelectMove(context.Background(), GameView{})
	if err != nil {
		t.Fatalf("SelectMove error = %v", err)
	}
	if move != 2 {
		t.Fatalf("move = %d, want 2", move)
	}
	if !called {
		t.Fatalf("agent function was not called")
	}
}

func TestGameAccessorsAndSetAgent(t *testing.T) {
	game := NewGame(nil, nil)

	if game.Board().MoveCount() != 0 {
		t.Fatalf("initial Board MoveCount = %d, want 0", game.Board().MoveCount())
	}
	if len(game.Turns()) != 0 {
		t.Fatalf("initial Turns length = %d, want 0", len(game.Turns()))
	}

	clone := game.Board()
	clone.next = PlayerTwo
	if game.Board().NextPlayer() != PlayerOne {
		t.Fatalf("mutating Board() clone should not affect game state")
	}

	game.turns = append(game.turns, Turn{Move: Move{Column: 1}})
	turns := game.Turns()
	turns[0].Move.Column = 6
	if game.turns[0].Move.Column != 1 {
		t.Fatalf("mutating Turns() copy should not affect game turns")
	}

	game.agents = nil
	agent := AgentFunc(func(ctx context.Context, view GameView) (int, error) { return 0, nil })
	game.SetAgent(PlayerOne, agent)
	if game.agents[PlayerOne] == nil {
		t.Fatalf("SetAgent did not install agent")
	}
}

func TestGameStepSuccess(t *testing.T) {
	game := NewGame(
		AgentFunc(func(ctx context.Context, view GameView) (int, error) { return 0, nil }),
		AgentFunc(func(ctx context.Context, view GameView) (int, error) { return 1, nil }),
	)

	first, err := game.Step(context.Background())
	if err != nil {
		t.Fatalf("first Step error = %v", err)
	}
	if first.Move.Player != PlayerOne || first.Move.Column != 0 {
		t.Fatalf("first move = %+v, want player one in column 0", first.Move)
	}

	second, err := game.Step(context.Background())
	if err != nil {
		t.Fatalf("second Step error = %v", err)
	}
	if second.Move.Player != PlayerTwo || second.Move.Column != 1 {
		t.Fatalf("second move = %+v, want player two in column 1", second.Move)
	}
	if len(game.Turns()) != 2 {
		t.Fatalf("Turns length = %d, want 2", len(game.Turns()))
	}
}

func TestGameStepErrors(t *testing.T) {
	t.Run("finished_game", func(t *testing.T) {
		game := NewGame(nil, nil)
		game.board.result = Result{Status: StatusWon, Winner: PlayerOne}
		if _, err := game.Step(context.Background()); !errors.Is(err, ErrGameFinished) {
			t.Fatalf("Step error = %v, want %v", err, ErrGameFinished)
		}
	})

	t.Run("missing_agent", func(t *testing.T) {
		game := NewGame(nil, nil)
		if _, err := game.Step(context.Background()); !errors.Is(err, ErrNoAgent) {
			t.Fatalf("Step error = %v, want %v", err, ErrNoAgent)
		}
	})

	t.Run("illegal_move", func(t *testing.T) {
		game := NewGame(
			AgentFunc(func(ctx context.Context, view GameView) (int, error) { return Columns, nil }),
			nil,
		)
		if _, err := game.Step(context.Background()); !errors.Is(err, ErrIllegalMove) {
			t.Fatalf("Step error = %v, want %v", err, ErrIllegalMove)
		}
	})

	t.Run("agent_cancelled", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		game := NewGame(
			AgentFunc(func(ctx context.Context, view GameView) (int, error) { return 0, ctx.Err() }),
			nil,
		)
		if _, err := game.Step(ctx); !errors.Is(err, ErrAgentCancelled) {
			t.Fatalf("Step error = %v, want %v", err, ErrAgentCancelled)
		}
	})

	t.Run("agent_error_passthrough", func(t *testing.T) {
		boom := errors.New("boom")
		game := NewGame(
			AgentFunc(func(ctx context.Context, view GameView) (int, error) { return 0, boom }),
			nil,
		)
		if _, err := game.Step(context.Background()); !errors.Is(err, boom) {
			t.Fatalf("Step error = %v, want %v", err, boom)
		}
	})
}

func TestGamePlay(t *testing.T) {
	game := NewGame(
		&sequenceAgent{moves: []int{0, 0, 0, 0}},
		&sequenceAgent{moves: []int{1, 1, 1}},
	)

	result, err := game.Play(context.Background())
	if err != nil {
		t.Fatalf("Play error = %v", err)
	}
	if result.Status != StatusWon || result.Winner != PlayerOne {
		t.Fatalf("result = %+v, want player one win", result)
	}
	if len(game.Turns()) != 7 {
		t.Fatalf("Turns length = %d, want 7", len(game.Turns()))
	}
}

type sequenceAgent struct {
	moves []int
	index int
}

func (a *sequenceAgent) SelectMove(ctx context.Context, view GameView) (int, error) {
	move := a.moves[a.index]
	a.index++
	return move, nil
}
