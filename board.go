package main

// Board stores one complete Connect Four position.
type Board struct {
	grid     [Rows][Columns]Player
	heights  [Columns]int
	next     Player
	ply      int
	result   Result
	lastMove Move
	hasLast  bool
}

// NewBoard returns the standard empty opening position.
func NewBoard() Board {
	return Board{
		next: PlayerOne,
		result: Result{
			Status: StatusInProgress,
		},
	}
}

// Clone returns a value copy of the board.
func (b Board) Clone() Board {
	return b
}

// NextPlayer reports whose turn it is.
func (b Board) NextPlayer() Player {
	return b.next
}

// MoveCount returns the number of moves already played.
func (b Board) MoveCount() int {
	return b.ply
}

// Result returns the cached game result.
func (b Board) Result() Result {
	return b.result
}

// Winner returns the winner when the game has been won.
func (b Board) Winner() Player {
	return b.result.Winner
}

// InProgress reports whether the game is still playable.
func (b Board) InProgress() bool {
	return b.result.Status == StatusInProgress
}

// IsTerminal reports whether the board is in a final state.
func (b Board) IsTerminal() bool {
	return b.result.Terminal()
}

// LastMove returns the most recent move if one exists.
func (b Board) LastMove() (Move, bool) {
	return b.lastMove, b.hasLast
}

// At returns the player in one cell or NoPlayer if the position is out of bounds.
func (b Board) At(row, column int) Player {
	if row < 0 || row >= Rows || column < 0 || column >= Columns {
		return NoPlayer
	}
	return b.grid[row][column]
}

// ColumnHeight returns how many tokens are currently stacked in a column.
func (b Board) ColumnHeight(column int) int {
	if column < 0 || column >= Columns {
		return 0
	}
	return b.heights[column]
}

// CanPlay reports whether a move in the given column is legal.
func (b Board) CanPlay(column int) bool {
	if column < 0 || column >= Columns {
		return false
	}
	if b.IsTerminal() {
		return false
	}
	return b.heights[column] < Rows
}

// LegalMoves returns all currently playable columns.
func (b Board) LegalMoves() []int {
	moves := make([]int, 0, Columns)
	for column := 0; column < Columns; column++ {
		if b.CanPlay(column) {
			moves = append(moves, column)
		}
	}
	return moves
}

// LegalMoveMask returns a fixed-width legal-action mask for search and training.
func (b Board) LegalMoveMask() [Columns]bool {
	var mask [Columns]bool
	for column := 0; column < Columns; column++ {
		mask[column] = b.CanPlay(column)
	}
	return mask
}

// Apply mutates the board by dropping a token into one column.
func (b *Board) Apply(column int) (Move, error) {
	if b.IsTerminal() {
		return Move{}, ErrGameFinished
	}
	if column < 0 || column >= Columns {
		return Move{}, ErrInvalidColumn
	}
	if b.heights[column] >= Rows {
		return Move{}, ErrColumnFull
	}

	row := b.heights[column]
	player := b.next

	b.grid[row][column] = player
	b.heights[column]++
	b.ply++

	move := Move{
		Player: player,
		Column: column,
		Row:    row,
		Ply:    b.ply,
	}
	b.lastMove = move
	b.hasLast = true

	if b.hasConnect(row, column, player) {
		b.result = Result{
			Status: StatusWon,
			Winner: player,
		}
	} else if b.ply == Rows*Columns {
		b.result = Result{
			Status: StatusDraw,
			Winner: NoPlayer,
		}
	} else {
		b.next = player.Opponent()
	}

	return move, nil
}

// WithMove returns a new board with one move applied.
func (b Board) WithMove(column int) (Board, Move, error) {
	next := b.Clone()
	move, err := next.Apply(column)
	return next, move, err
}

// hasConnect checks the four directions that can complete a line.
func (b Board) hasConnect(row, column int, player Player) bool {
	directions := [][2]int{
		{1, 0},
		{0, 1},
		{1, 1},
		{1, -1},
	}

	for _, direction := range directions {
		total := 1
		total += b.countDirection(row, column, direction[0], direction[1], player)
		total += b.countDirection(row, column, -direction[0], -direction[1], player)
		if total >= ConnectN {
			return true
		}
	}

	return false
}

// countDirection walks one ray until it leaves the board or the line breaks.
func (b Board) countDirection(row, column, rowDelta, columnDelta int, player Player) int {
	count := 0
	for {
		row += rowDelta
		column += columnDelta

		if row < 0 || row >= Rows || column < 0 || column >= Columns {
			return count
		}
		if b.grid[row][column] != player {
			return count
		}

		count++
	}
}
