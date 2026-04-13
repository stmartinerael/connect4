package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"math/rand"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	connect4 "connect4"
)

func main() {
	if err := run(os.Args[1:], os.Stdin, os.Stdout, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run(args []string, stdin io.Reader, stdout, stderr io.Writer) error {
	if len(args) == 0 {
		printUsage(stderr)
		return nil
	}

	switch args[0] {
	case "play":
		return runPlay(args[1:], stdin, stdout)
	case "selfplay":
		return runSelfPlay(args[1:], stdout)
	case "train":
		return runTrain(args[1:], stdout)
	case "eval":
		return runEval(args[1:], stdout)
	case "predict":
		return runPredict(args[1:], stdout)
	case "help", "-h", "--help":
		printUsage(stdout)
		return nil
	default:
		return fmt.Errorf("unknown subcommand %q", args[0])
	}
}

func runPlay(args []string, stdin io.Reader, stdout io.Writer) error {
	fs := flag.NewFlagSet("play", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	playerOne := fs.String("player1", "human", "agent for player one")
	playerTwo := fs.String("player2", "mcts", "agent for player two")
	modelOne := fs.String("model1", "", "model path for player one")
	modelTwo := fs.String("model2", "", "model path for player two")
	simulations := fs.Int("simulations", 64, "mcts simulations")
	seed := fs.Int64("seed", 1, "random seed")
	if err := fs.Parse(args); err != nil {
		return err
	}

	rng := rand.New(rand.NewSource(*seed))
	game := connect4.NewGame(nil, nil)
	agentOne, err := buildAgent(*playerOne, *modelOne, *simulations, stdin, stdout, rand.New(rand.NewSource(rng.Int63())))
	if err != nil {
		return err
	}
	agentTwo, err := buildAgent(*playerTwo, *modelTwo, *simulations, stdin, stdout, rand.New(rand.NewSource(rng.Int63())))
	if err != nil {
		return err
	}
	game.SetAgent(connect4.PlayerOne, agentOne)
	game.SetAgent(connect4.PlayerTwo, agentTwo)

	for !game.Board().IsTerminal() {
		fmt.Fprintln(stdout, renderBoard(game.Board()))
		turn, err := game.Step(context.Background())
		if err != nil {
			return err
		}
		fmt.Fprintf(stdout, "%s played column %d\n", turn.Move.Player, turn.Move.Column)
	}

	result := game.Board().Result()
	fmt.Fprintln(stdout, renderBoard(game.Board()))
	fmt.Fprintf(stdout, "result: %s", result.Status)
	if result.Winner.Valid() {
		fmt.Fprintf(stdout, " winner=%s", result.Winner)
	}
	fmt.Fprintln(stdout)
	return nil
}

func runSelfPlay(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("selfplay", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	output := fs.String("out", filepath.Join("artifacts", "selfplay.jsonl"), "output replay path")
	games := fs.Int("games", 10, "number of games")
	modelPath := fs.String("model", "", "optional model path")
	simulations := fs.Int("simulations", 128, "mcts simulations")
	seed := fs.Int64("seed", 1, "random seed")
	if err := fs.Parse(args); err != nil {
		return err
	}

	if err := os.MkdirAll(filepath.Dir(*output), 0o755); err != nil {
		return err
	}

	agent, err := buildSearchAgent(*modelPath, *simulations, rand.New(rand.NewSource(*seed)))
	if err != nil {
		return err
	}
	runner := &connect4.SelfPlayRunner{
		Agent: agent,
	}

	allSamples := make([]connect4.TrainingSample, 0)
	for game := 0; game < *games; game++ {
		episode, err := runner.PlayEpisode(context.Background())
		if err != nil {
			return err
		}
		allSamples = append(allSamples, episode.Samples...)
	}
	if err := connect4.WriteTrainingSamplesFile(*output, allSamples); err != nil {
		return err
	}
	fmt.Fprintf(stdout, "wrote %d samples to %s\n", len(allSamples), *output)
	return nil
}

func runTrain(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("train", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	input := fs.String("replay", filepath.Join("artifacts", "selfplay.jsonl"), "input replay file")
	modelPath := fs.String("model", "", "existing model path")
	output := fs.String("out", filepath.Join("artifacts", "model.json"), "output model path")
	epochs := fs.Int("epochs", 5, "number of passes over replay data")
	learningRate := fs.Float64("lr", 0.05, "learning rate")
	hidden := fs.String("hidden", "64", "comma-separated hidden sizes for new models")
	seed := fs.Int64("seed", 1, "random seed")
	if err := fs.Parse(args); err != nil {
		return err
	}

	samples, err := connect4.ReadTrainingSamplesFile(*input)
	if err != nil {
		return err
	}
	if len(samples) == 0 {
		return connect4.ErrReplayEmpty
	}

	model, err := loadOrInitModel(*modelPath, parseHiddenSizes(*hidden), rand.New(rand.NewSource(*seed)))
	if err != nil {
		return err
	}

	trainer := &connect4.DenseTrainer{
		Model:        model,
		LearningRate: *learningRate,
		Random:       rand.New(rand.NewSource(*seed)),
	}
	for epoch := 0; epoch < *epochs; epoch++ {
		if err := trainer.Train(context.Background(), samples); err != nil {
			return err
		}
	}

	if err := os.MkdirAll(filepath.Dir(*output), 0o755); err != nil {
		return err
	}
	if err := connect4.SaveDenseModel(*output, model); err != nil {
		return err
	}
	fmt.Fprintf(stdout, "trained %d samples for %d epochs -> %s\n", len(samples), *epochs, *output)
	return nil
}

func runEval(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("eval", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	playerOne := fs.String("player1", "mcts", "agent for player one")
	playerTwo := fs.String("player2", "random", "agent for player two")
	modelOne := fs.String("model1", "", "model path for player one")
	modelTwo := fs.String("model2", "", "model path for player two")
	games := fs.Int("games", 20, "number of games")
	simulations := fs.Int("simulations", 64, "mcts simulations")
	seed := fs.Int64("seed", 1, "random seed")
	if err := fs.Parse(args); err != nil {
		return err
	}

	rng := rand.New(rand.NewSource(*seed))
	wins := map[connect4.Player]int{}
	draws := 0
	for gameIndex := 0; gameIndex < *games; gameIndex++ {
		game := connect4.NewGame(nil, nil)
		agentOne, err := buildAgent(*playerOne, *modelOne, *simulations, strings.NewReader(""), io.Discard, rand.New(rand.NewSource(rng.Int63())))
		if err != nil {
			return err
		}
		agentTwo, err := buildAgent(*playerTwo, *modelTwo, *simulations, strings.NewReader(""), io.Discard, rand.New(rand.NewSource(rng.Int63())))
		if err != nil {
			return err
		}
		game.SetAgent(connect4.PlayerOne, agentOne)
		game.SetAgent(connect4.PlayerTwo, agentTwo)
		result, err := game.Play(context.Background())
		if err != nil {
			return err
		}
		if result.Status == connect4.StatusDraw {
			draws++
		} else {
			wins[result.Winner]++
		}
	}

	fmt.Fprintf(stdout, "games=%d player_one=%d player_two=%d draws=%d\n", *games, wins[connect4.PlayerOne], wins[connect4.PlayerTwo], draws)
	return nil
}

func runPredict(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("predict", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	modelPath := fs.String("model", "", "model path")
	movesArg := fs.String("moves", "", "comma-separated move list")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *modelPath == "" {
		return errors.New("predict requires -model")
	}

	model, err := connect4.LoadDenseModel(*modelPath)
	if err != nil {
		return err
	}
	board, err := boardFromMoves(*movesArg)
	if err != nil {
		return err
	}

	evaluator := connect4.DensePolicyEvaluator{Model: model}
	evaluation, err := evaluator.Evaluate(context.Background(), board, board.NextPlayer())
	if err != nil {
		return err
	}
	fmt.Fprintln(stdout, renderBoard(board))
	fmt.Fprintf(stdout, "value=%.4f policy=%v\n", evaluation.Value, evaluation.Policy)
	return nil
}

func buildAgent(kind, modelPath string, simulations int, stdin io.Reader, stdout io.Writer, rng *rand.Rand) (connect4.Agent, error) {
	switch kind {
	case "human":
		return connect4.NewHumanAgent(stdin, stdout), nil
	case "random":
		return connect4.RandomAgent{Random: rng}, nil
	case "policy", "dense-model":
		if modelPath == "" {
			return nil, errors.New("policy agent requires -model")
		}
		model, err := connect4.LoadDenseModel(modelPath)
		if err != nil {
			return nil, err
		}
		return connect4.PolicyAgent{
			Evaluator: connect4.DensePolicyEvaluator{Model: model},
		}, nil
	case "mcts":
		return buildSearchAgent(modelPath, simulations, rng)
	default:
		return nil, fmt.Errorf("unknown agent %q", kind)
	}
}

func buildSearchAgent(modelPath string, simulations int, rng *rand.Rand) (*connect4.MCTSAgent, error) {
	var evaluator connect4.PolicyEvaluator = connect4.UniformPolicyEvaluator{}
	if modelPath != "" {
		model, err := connect4.LoadDenseModel(modelPath)
		if err != nil {
			return nil, err
		}
		evaluator = connect4.DensePolicyEvaluator{Model: model}
	}
	config := connect4.DefaultMCTSConfig()
	config.Simulations = simulations
	config.EnableRootNoise = false
	config.Random = rng
	return &connect4.MCTSAgent{
		Evaluator: evaluator,
		Config:    config,
	}, nil
}

func loadOrInitModel(path string, hidden []int, rng *rand.Rand) (*connect4.DenseModel, error) {
	if path != "" {
		return connect4.LoadDenseModel(path)
	}
	encoded := connect4.PlaneEncoder{}.Encode(connect4.NewBoard(), connect4.PlayerOne)
	return connect4.NewDenseModel(len(encoded.Data), hidden, rng), nil
}

func parseHiddenSizes(raw string) []int {
	if strings.TrimSpace(raw) == "" {
		return []int{64}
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
		return []int{64}
	}
	return sizes
}

func boardFromMoves(raw string) (connect4.Board, error) {
	board := connect4.NewBoard()
	if strings.TrimSpace(raw) == "" {
		return board, nil
	}
	parts := strings.Split(raw, ",")
	for _, part := range parts {
		column, err := strconv.Atoi(strings.TrimSpace(part))
		if err != nil {
			return connect4.Board{}, err
		}
		next, _, err := board.WithMove(column)
		if err != nil {
			return connect4.Board{}, err
		}
		board = next
	}
	return board, nil
}

func renderBoard(board connect4.Board) string {
	var b strings.Builder
	for row := connect4.Rows - 1; row >= 0; row-- {
		for column := 0; column < connect4.Columns; column++ {
			switch board.At(row, column) {
			case connect4.PlayerOne:
				b.WriteString("X ")
			case connect4.PlayerTwo:
				b.WriteString("O ")
			default:
				b.WriteString(". ")
			}
		}
		b.WriteByte('\n')
	}
	b.WriteString("0 1 2 3 4 5 6\n")
	return b.String()
}

func printUsage(w io.Writer) {
	fmt.Fprintln(w, "connect4 play|selfplay|train|eval|predict")
}
