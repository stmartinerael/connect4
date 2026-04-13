package connect4

import "context"

type Agent interface {
	SelectMove(ctx context.Context, view GameView) (int, error)
}

type AgentFunc func(ctx context.Context, view GameView) (int, error)

func (fn AgentFunc) SelectMove(ctx context.Context, view GameView) (int, error) {
	return fn(ctx, view)
}

type GameView struct {
	Position PositionView
	Player   Player
}

func NewGameView(board Board) GameView {
	return GameView{
		Position: board,
		Player:   board.NextPlayer(),
	}
}

type Turn struct {
	Move   Move
	Result Result
}

type Game struct {
	board  Board
	agents map[Player]Agent
	turns  []Turn
}

func NewGame(playerOne Agent, playerTwo Agent) *Game {
	return &Game{
		board: NewBoard(),
		agents: map[Player]Agent{
			PlayerOne: playerOne,
			PlayerTwo: playerTwo,
		},
	}
}

func (g *Game) Board() Board {
	return g.board.Clone()
}

func (g *Game) Turns() []Turn {
	turns := make([]Turn, len(g.turns))
	copy(turns, g.turns)
	return turns
}

func (g *Game) SetAgent(player Player, agent Agent) {
	if g.agents == nil {
		g.agents = make(map[Player]Agent, 2)
	}
	g.agents[player] = agent
}

func (g *Game) Step(ctx context.Context) (Turn, error) {
	if g.board.IsTerminal() {
		return Turn{}, ErrGameFinished
	}

	player := g.board.NextPlayer()
	agent := g.agents[player]
	if agent == nil {
		return Turn{}, ErrNoAgent
	}

	column, err := agent.SelectMove(ctx, NewGameView(g.board))
	if err != nil {
		if ctx.Err() != nil {
			return Turn{}, ErrAgentCancelled
		}
		return Turn{}, err
	}

	if !g.board.CanPlay(column) {
		return Turn{}, ErrIllegalMove
	}

	move, err := g.board.Apply(column)
	if err != nil {
		return Turn{}, err
	}

	turn := Turn{
		Move:   move,
		Result: g.board.Result(),
	}
	g.turns = append(g.turns, turn)
	return turn, nil
}

func (g *Game) Play(ctx context.Context) (Result, error) {
	for !g.board.IsTerminal() {
		if _, err := g.Step(ctx); err != nil {
			return Result{}, err
		}
	}
	return g.board.Result(), nil
}
