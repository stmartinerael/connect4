package main

import (
	"bufio"
	"context"
	"flag"
	"fmt"
	"io"
	"math/rand"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

func main() {
	if err := run(os.Args[1:], os.Stdin, os.Stdout, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run(args []string, stdin io.Reader, stdout, stderr io.Writer) error {
	if len(args) == 0 {
		printUsage(stdout)
		return nil
	}

	switch args[0] {
	case "play":
		return runPlay(args[1:], stdin, stdout, stderr)
	case "selfplay":
		return runSelfPlay(args[1:], stdout, stderr)
	case "train":
		return runTrain(args[1:], stdout, stderr)
	case "eval":
		return runEval(args[1:], stdout, stderr)
	case "predict":
		return runPredict(args[1:], stdout, stderr)
	case "help", "-h", "--help":
		printUsage(stdout)
		return nil
	default:
		printUsage(stderr)
		return fmt.Errorf("unknown subcommand %q", args[0])
	}
}

func runPlay(args []string, stdin io.Reader, stdout, stderr io.Writer) error {
	fs := newFlagSet("play", stderr, "Play a local terminal game.")
	playerOne := fs.String("player1", "human", "controller for player one: human|random|mcts|model")
	playerTwo := fs.String("player2", "mcts", "controller for player two: human|random|mcts|model")
	modelOne := fs.String("model1", "", "model path for player one")
	modelTwo := fs.String("model2", "", "model path for player two")
	simulations := fs.Int("simulations", 64, "MCTS simulations per move")
	seed := fs.Int64("seed", 1, "random seed")
	if err := fs.Parse(args); err != nil {
		return err
	}

	rng := rand.New(rand.NewSource(*seed))
	one, err := buildController(*playerOne, *modelOne, *simulations, stdin, stdout, rand.New(rand.NewSource(rng.Int63())), false)
	if err != nil {
		return err
	}
	two, err := buildController(*playerTwo, *modelTwo, *simulations, stdin, stdout, rand.New(rand.NewSource(rng.Int63())), false)
	if err != nil {
		return err
	}

	board := NewBoard()
	for !board.IsTerminal() {
		fmt.Fprintln(stdout, renderBoard(board))
		controller := one
		if board.NextPlayer() == PlayerTwo {
			controller = two
		}
		column, err := controller.SelectMove(context.Background(), board)
		if err != nil {
			return err
		}
		next, move, err := board.WithMove(column)
		if err != nil {
			return err
		}
		fmt.Fprintf(stdout, "%s played column %d\n", move.Player, move.Column)
		board = next
	}

	fmt.Fprintln(stdout, renderBoard(board))
	fmt.Fprintf(stdout, "result: %s", board.Result().Status)
	if board.Winner().Valid() {
		fmt.Fprintf(stdout, " winner=%s", board.Winner())
	}
	fmt.Fprintln(stdout)
	return nil
}

func runSelfPlay(args []string, stdout, stderr io.Writer) error {
	fs := newFlagSet("selfplay", stderr, "Generate replay samples by self-play.")
	output := fs.String("out", filepath.Join("artifacts", "selfplay.jsonl"), "output replay path")
	games := fs.Int("games", 10, "number of self-play games")
	modelPath := fs.String("model", "", "optional model path")
	simulations := fs.Int("simulations", 128, "MCTS simulations per move")
	seed := fs.Int64("seed", 1, "random seed")
	if err := fs.Parse(args); err != nil {
		return err
	}

	model, err := loadModelIfPresent(*modelPath)
	if err != nil {
		return err
	}
	config := defaultSelfPlayConfig()
	config.Games = *games
	config.Search.Simulations = *simulations
	config.Search.Random = rand.New(rand.NewSource(*seed))

	samples, err := generateSelfPlay(context.Background(), model, config)
	if err != nil {
		return err
	}

	if err := os.MkdirAll(filepath.Dir(*output), 0o755); err != nil {
		return err
	}
	if err := WriteTrainingSamplesFile(*output, samples); err != nil {
		return err
	}
	fmt.Fprintf(stdout, "wrote %d samples to %s\n", len(samples), *output)
	return nil
}

func runTrain(args []string, stdout, stderr io.Writer) error {
	fs := newFlagSet("train", stderr, "Train or update a dense model from replay samples.")
	input := fs.String("replay", filepath.Join("artifacts", "selfplay.jsonl"), "input replay file")
	modelPath := fs.String("model", "", "existing model checkpoint")
	output := fs.String("out", filepath.Join("artifacts", "model.json"), "output model path")
	epochs := fs.Int("epochs", 5, "epochs over replay data")
	learningRate := fs.Float64("lr", 0.05, "learning rate")
	hidden := fs.String("hidden", "64,64", "comma-separated hidden sizes when initializing a new model")
	seed := fs.Int64("seed", 1, "random seed")
	if err := fs.Parse(args); err != nil {
		return err
	}

	samples, err := ReadTrainingSamplesFile(*input)
	if err != nil {
		return err
	}
	if len(samples) == 0 {
		return ErrReplayEmpty
	}

	model, err := loadOrInitModel(*modelPath, parseHiddenSizes(*hidden), rand.New(rand.NewSource(*seed)))
	if err != nil {
		return err
	}

	if err := trainModel(context.Background(), model, samples, TrainConfig{
		Epochs:       *epochs,
		LearningRate: *learningRate,
		Random:       rand.New(rand.NewSource(*seed)),
	}); err != nil {
		return err
	}

	if err := os.MkdirAll(filepath.Dir(*output), 0o755); err != nil {
		return err
	}
	if err := SaveDenseModel(*output, model); err != nil {
		return err
	}
	fmt.Fprintf(stdout, "trained %d samples for %d epochs -> %s\n", len(samples), *epochs, *output)
	return nil
}

func runEval(args []string, stdout, stderr io.Writer) error {
	fs := newFlagSet("eval", stderr, "Evaluate two controllers against each other.")
	playerOne := fs.String("player1", "mcts", "controller for player one")
	playerTwo := fs.String("player2", "random", "controller for player two")
	modelOne := fs.String("model1", "", "model path for player one")
	modelTwo := fs.String("model2", "", "model path for player two")
	games := fs.Int("games", 20, "number of evaluation games")
	simulations := fs.Int("simulations", 64, "MCTS simulations per move")
	seed := fs.Int64("seed", 1, "random seed")
	if err := fs.Parse(args); err != nil {
		return err
	}

	rng := rand.New(rand.NewSource(*seed))
	wins := map[Player]int{}
	draws := 0
	for index := 0; index < *games; index++ {
		one, err := buildController(*playerOne, *modelOne, *simulations, strings.NewReader(""), io.Discard, rand.New(rand.NewSource(rng.Int63())), false)
		if err != nil {
			return err
		}
		two, err := buildController(*playerTwo, *modelTwo, *simulations, strings.NewReader(""), io.Discard, rand.New(rand.NewSource(rng.Int63())), false)
		if err != nil {
			return err
		}
		board, err := playGame(context.Background(), one, two)
		if err != nil {
			return err
		}
		if board.Result().Status == StatusDraw {
			draws++
		} else {
			wins[board.Winner()]++
		}
	}

	fmt.Fprintf(stdout, "games=%d player_one=%d player_two=%d draws=%d\n", *games, wins[PlayerOne], wins[PlayerTwo], draws)
	return nil
}

func runPredict(args []string, stdout, stderr io.Writer) error {
	fs := newFlagSet("predict", stderr, "Inspect policy/value output for a position.")
	modelPath := fs.String("model", "", "model path")
	movesArg := fs.String("moves", "", "comma-separated move list")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *modelPath == "" {
		fs.Usage()
		return fmt.Errorf("predict requires -model")
	}

	model, err := LoadDenseModel(*modelPath)
	if err != nil {
		return err
	}
	board, err := boardFromMoves(*movesArg)
	if err != nil {
		return err
	}
	output, err := predictBoard(model, board, board.NextPlayer())
	if err != nil {
		return err
	}
	fmt.Fprintln(stdout, renderBoard(board))
	fmt.Fprintf(stdout, "value=%.4f policy=%v\n", output.Value, output.Policy)
	return nil
}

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

func printUsage(w io.Writer) {
	fmt.Fprintln(w, "Usage: go run . <command> [flags]")
	fmt.Fprintln(w, "Commands: play, selfplay, train, eval, predict")
}

func buildController(kind, modelPath string, simulations int, stdin io.Reader, stdout io.Writer, rng *rand.Rand, selfPlay bool) (*Controller, error) {
	controller := &Controller{
		Kind:   kind,
		Search: defaultSearchConfig(),
		Random: rng,
		Output: stdout,
	}
	controller.Search.Simulations = simulations
	controller.Search.EnableRootNoise = selfPlay
	controller.Search.Random = rng
	if kind == "human" {
		controller.Input = bufio.NewReader(stdin)
	}
	if kind == "model" || kind == "dense-model" || kind == "policy" {
		if modelPath == "" {
			return nil, fmt.Errorf("%s controller requires -model", kind)
		}
		model, err := loadModelIfPresent(modelPath)
		if err != nil {
			return nil, err
		}
		controller.Model = model
	}
	if kind == "mcts" {
		model, err := loadModelIfPresent(modelPath)
		if err != nil {
			return nil, err
		}
		controller.Model = model
	}
	return controller, nil
}

func loadModelIfPresent(path string) (*DenseModel, error) {
	if path == "" {
		return nil, nil
	}
	return LoadDenseModel(path)
}

func loadOrInitModel(path string, hidden []int, rng *rand.Rand) (*DenseModel, error) {
	if path != "" {
		return LoadDenseModel(path)
	}
	encoded := encodeBoard(NewBoard(), PlayerOne)
	return NewDenseModel(len(encoded.Data), hidden, rng), nil
}

func parseHiddenSizes(raw string) []int {
	if strings.TrimSpace(raw) == "" {
		return []int{64, 64}
	}
	parts := strings.Split(raw, ",")
	sizes := make([]int, 0, len(parts))
	for _, part := range parts {
		size, err := strconv.Atoi(strings.TrimSpace(part))
		if err == nil && size > 0 {
			sizes = append(sizes, size)
		}
	}
	if len(sizes) == 0 {
		return []int{64, 64}
	}
	return sizes
}

func boardFromMoves(raw string) (Board, error) {
	board := NewBoard()
	if strings.TrimSpace(raw) == "" {
		return board, nil
	}
	parts := strings.Split(raw, ",")
	for _, part := range parts {
		column, err := strconv.Atoi(strings.TrimSpace(part))
		if err != nil {
			return Board{}, err
		}
		next, _, err := board.WithMove(column)
		if err != nil {
			return Board{}, err
		}
		board = next
	}
	return board, nil
}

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
