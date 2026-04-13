package main

import (
	"bufio"
	"flag"
	"fmt"
	"io"
	"math/rand"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

const (
	artifactDir        = "artifacts"
	defaultReplayFile  = artifactDir + "/selfplay.jsonl"
	defaultModelFile   = artifactDir + "/model.json"
	controllerHelpText = "human|random|mcts|model"
)

// newFlagSet creates one command flag set with shared help text.
func newFlagSet(name string, output io.Writer, description string) *flag.FlagSet {
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	fs.SetOutput(output)
	fs.Usage = func() {
		fmt.Fprintf(output, "Usage: %s %s [flags]\n", os.Args[0], name)
		fmt.Fprintln(output, description)
		fs.PrintDefaults()
	}
	return fs
}

// addVerbosityFlags adds the shared quiet and verbose flags.
func addVerbosityFlags(fs *flag.FlagSet) (*bool, *bool) {
	quiet := fs.Bool("quiet", false, "suppress periodic progress output")
	verbose := fs.Bool("verbose", false, "print more detailed progress output")
	return quiet, verbose
}

// printUsage shows the top-level command list.
func printUsage(w io.Writer) {
	fmt.Fprintln(w, "Usage: go run . <command> [flags]")
	fmt.Fprintln(w, "Commands: play, selfplay, autotrain, train, eval, predict")
}

// buildController creates one controller from CLI settings.
func buildController(kind, modelPath string, simulations int, stdin io.Reader, stdout io.Writer, rng *rand.Rand, searchConfig SearchConfig) (*Controller, error) {
	model, err := loadModelIfPresent(modelPath)
	if err != nil {
		return nil, err
	}
	return buildControllerWithModel(kind, model, simulations, stdin, stdout, rng, searchConfig)
}

// buildControllerWithModel creates one controller when the caller already has a model in memory.
func buildControllerWithModel(kind string, model *DenseModel, simulations int, stdin io.Reader, stdout io.Writer, rng *rand.Rand, searchConfig SearchConfig) (*Controller, error) {
	controller := &Controller{
		Kind:   kind,
		Search: searchConfig,
		Random: rng,
		Output: stdout,
	}
	controller.Search.Simulations = simulations
	controller.Search.Random = rng
	if kind == "human" {
		controller.Input = bufio.NewReader(stdin)
	}
	switch kind {
	case "human", "random":
		return controller, nil
	case "model", "mcts":
		if model == nil && kind == "model" {
			return nil, fmt.Errorf("%s controller requires -model", kind)
		}
		controller.Model = model
		return controller, nil
	default:
		return nil, fmt.Errorf("unknown controller %q", kind)
	}
}

// loadModelIfPresent loads a checkpoint only when the caller provides a path.
func loadModelIfPresent(path string) (*DenseModel, error) {
	if path == "" {
		return nil, nil
	}
	return LoadDenseModel(path)
}

// loadOrInitModel reuses a checkpoint or creates a new model with the given shape.
func loadOrInitModel(path string, hidden []int, rng *rand.Rand) (*DenseModel, error) {
	if path != "" {
		return LoadDenseModel(path)
	}
	encoded := encodeBoard(NewBoard(), PlayerOne)
	return NewDenseModel(len(encoded.Data), hidden, rng), nil
}

// parseHiddenSizes validates a comma-separated hidden-layer list such as 64,64.
func parseHiddenSizes(raw string) ([]int, error) {
	if strings.TrimSpace(raw) == "" {
		return []int{64, 64}, nil
	}
	parts := strings.Split(raw, ",")
	sizes := make([]int, 0, len(parts))
	for index, part := range parts {
		token := strings.TrimSpace(part)
		size, err := strconv.Atoi(token)
		if err != nil || size <= 0 {
			return nil, fmt.Errorf("invalid -hidden value at position %d: %q", index+1, token)
		}
		sizes = append(sizes, size)
	}
	return sizes, nil
}

// boardFromMoves replays a comma-separated move list such as 3,3,2,4.
func boardFromMoves(raw string) (Board, error) {
	board := NewBoard()
	if strings.TrimSpace(raw) == "" {
		return board, nil
	}
	parts := strings.Split(raw, ",")
	for index, part := range parts {
		token := strings.TrimSpace(part)
		column, err := strconv.Atoi(token)
		if err != nil {
			return Board{}, fmt.Errorf("invalid move token %d (%q)", index+1, token)
		}
		next, _, err := board.WithMove(column)
		if err != nil {
			return Board{}, fmt.Errorf("invalid move token %d (%q): %w", index+1, token, err)
		}
		board = next
	}
	return board, nil
}

// renderBoard returns the plain-text board used by the terminal commands.
func renderBoard(board Board) string {
	var out strings.Builder
	for row := Rows - 1; row >= 0; row-- {
		for column := 0; column < Columns; column++ {
			switch board.At(row, column) {
			case PlayerOne:
				out.WriteString("X ")
			case PlayerTwo:
				out.WriteString("O ")
			default:
				out.WriteString(". ")
			}
		}
		out.WriteByte('\n')
	}
	out.WriteString("0 1 2 3 4 5 6\n")
	return out.String()
}

// ensureArtifactDir creates the parent directory for one output file.
func ensureArtifactDir(path string) error {
	return os.MkdirAll(filepath.Dir(path), 0o755)
}
