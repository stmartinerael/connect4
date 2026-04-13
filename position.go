package connect4

// PositionView exposes the read-only game state needed by agents and ML code
// without requiring dependence on the concrete Board representation.
type PositionView interface {
	At(row, column int) Player
	NextPlayer() Player
	MoveCount() int
	Result() Result
	IsTerminal() bool
	LegalMoveMask() [Columns]bool
}

var _ PositionView = Board{}
