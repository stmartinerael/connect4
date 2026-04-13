package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"time"
)

const (
	defaultPromotionThreshold = 0.55
	defaultSearchMode         = "random_then_evolve"
	historyFileName           = "history.jsonl"
)

// AutoTrainConfig controls the long-running self-play, train, and promote loop.
type AutoTrainConfig struct {
	ArtifactsDir        string
	Rounds              int
	MaxFailedPromotions int
	EvalGames           int
	BaselineGames       int
	WarmupRounds        int
	TopK                int
	EvalSimulations     int
	PromotionThreshold  float64
	SearchMode          string
	BaseExperiment      ExperimentConfig
	Seed                int64
	Progress            *Progress
}

// ExperimentConfig is one candidate neural-net and self-play configuration.
type ExperimentConfig struct {
	Hidden        []int   `json:"hidden"`
	Epochs        int     `json:"epochs"`
	LearningRate  float64 `json:"learning_rate"`
	SelfPlayGames int     `json:"selfplay_games"`
	Simulations   int     `json:"simulations"`
}

// PromotionResult records whether a candidate became the new best model.
type PromotionResult struct {
	Promoted         bool    `json:"promoted"`
	Threshold        float64 `json:"threshold"`
	NonDrawWinRate   float64 `json:"non_draw_win_rate"`
	FailedPromotions int     `json:"failed_promotions"`
}

// RunPointer points to the latest or best run summary and checkpoint.
type RunPointer struct {
	RunID       string `json:"run_id"`
	Round       int    `json:"round"`
	SummaryPath string `json:"summary_path"`
	ModelPath   string `json:"model_path"`
}

// ExperimentSummary stores one full training round on disk and in history.
type ExperimentSummary struct {
	RunID         string           `json:"run_id"`
	Round         int              `json:"round"`
	StartedAt     string           `json:"started_at"`
	SearchPhase   string           `json:"search_phase"`
	Config        ExperimentConfig `json:"config"`
	ReplayPath    string           `json:"replay_path"`
	ReplaySamples int              `json:"replay_samples"`
	ModelPath     string           `json:"model_path"`
	VsBest        MatchSummary     `json:"vs_best"`
	VsBaseline    MatchSummary     `json:"vs_baseline"`
	Metrics       []EpochMetrics   `json:"metrics"`
	FinalMetrics  EpochMetrics     `json:"final_metrics"`
	Promotion     PromotionResult  `json:"promotion"`
	Score         float64          `json:"score"`
}

// AutoTrainResult is the top-level result from one autotrain run.
type AutoTrainResult struct {
	Best    *RunPointer
	Latest  *RunPointer
	History []ExperimentSummary
}

// defaultAutoTrainConfig returns practical defaults for iterative training.
func defaultAutoTrainConfig() AutoTrainConfig {
	return AutoTrainConfig{
		ArtifactsDir:        artifactDir,
		Rounds:              10,
		MaxFailedPromotions: 3,
		EvalGames:           40,
		BaselineGames:       20,
		WarmupRounds:        5,
		TopK:                3,
		EvalSimulations:     128,
		PromotionThreshold:  defaultPromotionThreshold,
		SearchMode:          defaultSearchMode,
		BaseExperiment: ExperimentConfig{
			Hidden:        []int{64, 64},
			Epochs:        5,
			LearningRate:  0.02,
			SelfPlayGames: 200,
			Simulations:   128,
		},
		Seed: 1,
	}
}

// normalized fills in missing settings and keeps values in safe ranges.
func (c AutoTrainConfig) normalized() AutoTrainConfig {
	out := c
	if out.ArtifactsDir == "" {
		out.ArtifactsDir = artifactDir
	}
	if out.Rounds <= 0 {
		out.Rounds = 1
	}
	if out.MaxFailedPromotions <= 0 {
		out.MaxFailedPromotions = 3
	}
	if out.EvalGames <= 0 {
		out.EvalGames = 20
	}
	if out.BaselineGames <= 0 {
		out.BaselineGames = 10
	}
	if out.WarmupRounds < 0 {
		out.WarmupRounds = 0
	}
	if out.TopK <= 0 {
		out.TopK = 1
	}
	if out.EvalSimulations <= 0 {
		out.EvalSimulations = 64
	}
	if out.PromotionThreshold <= 0 || out.PromotionThreshold > 1 {
		out.PromotionThreshold = defaultPromotionThreshold
	}
	switch out.SearchMode {
	case "", "random_then_evolve":
		out.SearchMode = defaultSearchMode
	case "random", "evolve":
	default:
		out.SearchMode = defaultSearchMode
	}
	out.BaseExperiment = out.BaseExperiment.normalized()
	return out
}

// normalized fills in missing candidate values.
func (c ExperimentConfig) normalized() ExperimentConfig {
	out := c
	if len(out.Hidden) == 0 {
		out.Hidden = []int{64, 64}
	}
	if out.Epochs <= 0 {
		out.Epochs = 5
	}
	if out.LearningRate <= 0 {
		out.LearningRate = 0.02
	}
	if out.SelfPlayGames <= 0 {
		out.SelfPlayGames = 200
	}
	if out.Simulations <= 0 {
		out.Simulations = 128
	}
	return out
}

// autoTrain runs repeated self-play, training, evaluation, and promotion rounds.
func autoTrain(ctx context.Context, config AutoTrainConfig) (AutoTrainResult, error) {
	config = config.normalized()
	if err := os.MkdirAll(filepath.Join(config.ArtifactsDir, "runs"), 0o755); err != nil {
		return AutoTrainResult{}, err
	}

	history, err := loadExperimentHistory(filepath.Join(config.ArtifactsDir, historyFileName))
	if err != nil {
		return AutoTrainResult{}, err
	}
	best, err := loadRunPointer(filepath.Join(config.ArtifactsDir, "best.json"))
	if err != nil {
		return AutoTrainResult{}, err
	}
	nextRound := len(history) + 1
	failedPromotions := trailingFailedPromotions(history)

	if config.Progress != nil {
		config.Progress.Startf(
			"starting rounds=%d artifacts=%s search_mode=%s eval_games=%d baseline_games=%d",
			config.Rounds,
			config.ArtifactsDir,
			config.SearchMode,
			config.EvalGames,
			config.BaselineGames,
		)
	}

	for step := 0; step < config.Rounds; step++ {
		if err := ctx.Err(); err != nil {
			return AutoTrainResult{}, err
		}

		round := nextRound + step
		runID := fmt.Sprintf("run-%03d", round)
		runDir := filepath.Join(config.ArtifactsDir, "runs", runID)
		if err := os.MkdirAll(runDir, 0o755); err != nil {
			return AutoTrainResult{}, err
		}

		phase, experiment := pickExperimentConfig(config, history, round)
		if config.Progress != nil {
			config.Progress.Maybef(
				"round=%d phase=%s hidden=%v epochs=%d lr=%.4f selfplay_games=%d simulations=%d",
				round,
				phase,
				experiment.Hidden,
				experiment.Epochs,
				experiment.LearningRate,
				experiment.SelfPlayGames,
				experiment.Simulations,
			)
		}

		bestModel, err := loadBestModel(best)
		if err != nil {
			return AutoTrainResult{}, err
		}

		samples, replayPath, err := generateRoundReplay(ctx, runDir, bestModel, experiment, config.Progress, config.Seed+int64(round))
		if err != nil {
			return AutoTrainResult{}, err
		}

		model, metrics, modelPath, err := trainRoundModel(ctx, runDir, samples, experiment, config.Progress, config.Seed+1000+int64(round))
		if err != nil {
			return AutoTrainResult{}, err
		}

		vsBest, err := evaluateCandidate(ctx, bestModel, model, config, round, config.Progress)
		if err != nil {
			return AutoTrainResult{}, err
		}
		vsBaseline, err := evaluateBaseline(ctx, model, config, round, config.Progress)
		if err != nil {
			return AutoTrainResult{}, err
		}

		promotion := decidePromotion(best, vsBest, config.PromotionThreshold, failedPromotions)
		if promotion.Promoted {
			failedPromotions = 0
		} else {
			failedPromotions++
			promotion.FailedPromotions = failedPromotions
		}

		summary := ExperimentSummary{
			RunID:         runID,
			Round:         round,
			StartedAt:     time.Now().UTC().Format(time.RFC3339),
			SearchPhase:   phase,
			Config:        experiment,
			ReplayPath:    replayPath,
			ReplaySamples: len(samples),
			ModelPath:     modelPath,
			VsBest:        vsBest,
			VsBaseline:    vsBaseline,
			Metrics:       metrics,
			FinalMetrics:  metrics[len(metrics)-1],
			Promotion:     promotion,
			Score:         scoreExperiment(vsBest, vsBaseline, best == nil),
		}
		if err := writeJSONFile(filepath.Join(runDir, "config.json"), experiment); err != nil {
			return AutoTrainResult{}, err
		}
		if err := writeJSONFile(filepath.Join(runDir, "metrics.json"), metrics); err != nil {
			return AutoTrainResult{}, err
		}
		if err := writeJSONFile(filepath.Join(runDir, "eval.json"), map[string]MatchSummary{
			"vs_best":     vsBest,
			"vs_baseline": vsBaseline,
		}); err != nil {
			return AutoTrainResult{}, err
		}
		summaryPath := filepath.Join(runDir, "summary.json")
		if err := writeJSONFile(summaryPath, summary); err != nil {
			return AutoTrainResult{}, err
		}
		if err := appendJSONLine(filepath.Join(config.ArtifactsDir, historyFileName), summary); err != nil {
			return AutoTrainResult{}, err
		}

		latest := &RunPointer{
			RunID:       runID,
			Round:       round,
			SummaryPath: summaryPath,
			ModelPath:   modelPath,
		}
		if err := writeJSONFile(filepath.Join(config.ArtifactsDir, "latest.json"), latest); err != nil {
			return AutoTrainResult{}, err
		}
		if promotion.Promoted {
			best = latest
			if err := writeJSONFile(filepath.Join(config.ArtifactsDir, "best.json"), latest); err != nil {
				return AutoTrainResult{}, err
			}
		}

		history = append(history, summary)
		if config.Progress != nil {
			config.Progress.Maybef(
				"round=%d promoted=%t best_run=%s vs_best=%.3f baseline=%.3f failed_promotions=%d",
				round,
				promotion.Promoted,
				best.RunID,
				vsBest.ScoreRate,
				vsBaseline.ScoreRate,
				failedPromotions,
			)
		}
		if failedPromotions >= config.MaxFailedPromotions {
			if config.Progress != nil {
				config.Progress.Finalf(
					"stopping round=%d reason=plateau failed_promotions=%d best_run=%s",
					round,
					failedPromotions,
					best.RunID,
				)
			}
			return AutoTrainResult{Best: best, Latest: latest, History: history}, nil
		}
	}

	if config.Progress != nil && best != nil {
		config.Progress.Finalf("completed rounds=%d best_run=%s latest_run=%s", config.Rounds, best.RunID, history[len(history)-1].RunID)
	}
	return AutoTrainResult{
		Best:    best,
		Latest:  latestPointer(history),
		History: history,
	}, nil
}

// generateRoundReplay writes one round's replay samples to the run directory.
func generateRoundReplay(ctx context.Context, runDir string, bestModel *DenseModel, experiment ExperimentConfig, progress *Progress, seed int64) ([]TrainingSample, string, error) {
	replayPath := filepath.Join(runDir, "replay.jsonl")
	replayProgress := childProgress(progress, "selfplay")
	samples, err := generateSelfPlay(ctx, bestModel, SelfPlayConfig{
		Games: experiment.SelfPlayGames,
		Search: SearchConfig{
			Simulations:     experiment.Simulations,
			EnableRootNoise: true,
			Random:          rand.New(rand.NewSource(seed)),
		},
		Progress: replayProgress,
	})
	if err != nil {
		return nil, "", err
	}
	if err := WriteTrainingSamplesFile(replayPath, samples); err != nil {
		return nil, "", err
	}
	return samples, replayPath, nil
}

// trainRoundModel builds and trains one fresh candidate model.
func trainRoundModel(ctx context.Context, runDir string, samples []TrainingSample, experiment ExperimentConfig, progress *Progress, seed int64) (*DenseModel, []EpochMetrics, string, error) {
	encoded := encodeBoard(NewBoard(), PlayerOne)
	model := NewDenseModel(len(encoded.Data), experiment.Hidden, rand.New(rand.NewSource(seed)))
	metrics, err := trainModel(ctx, model, samples, TrainConfig{
		Epochs:       experiment.Epochs,
		LearningRate: experiment.LearningRate,
		Random:       rand.New(rand.NewSource(seed + 1)),
		Progress:     childProgress(progress, "train"),
	})
	if err != nil {
		return nil, nil, "", err
	}
	modelPath := filepath.Join(runDir, "model.json")
	if err := SaveDenseModel(modelPath, model); err != nil {
		return nil, nil, "", err
	}
	return model, metrics, modelPath, nil
}

// evaluateCandidate compares one candidate model against the current best checkpoint.
func evaluateCandidate(ctx context.Context, bestModel, candidate *DenseModel, config AutoTrainConfig, round int, progress *Progress) (MatchSummary, error) {
	if bestModel == nil {
		return MatchSummary{Games: 0}, nil
	}
	search := defaultSearchConfig()
	search.Simulations = config.EvalSimulations
	search.EnableRootNoise = false
	return evaluateMatchup(ctx, EvalConfig{
		Player1Kind:  "mcts",
		Player2Kind:  "mcts",
		Player1Model: candidate,
		Player2Model: bestModel,
		Games:        config.EvalGames,
		Search:       search,
		Seed:         config.Seed + 10_000 + int64(round),
		Progress:     childProgress(progress, "eval-best"),
		Label:        "best",
	})
}

// evaluateBaseline compares the candidate against a fixed random baseline for visibility.
func evaluateBaseline(ctx context.Context, candidate *DenseModel, config AutoTrainConfig, round int, progress *Progress) (MatchSummary, error) {
	search := defaultSearchConfig()
	search.Simulations = config.EvalSimulations
	search.EnableRootNoise = false
	return evaluateMatchup(ctx, EvalConfig{
		Player1Kind:  "mcts",
		Player2Kind:  "random",
		Player1Model: candidate,
		Games:        config.BaselineGames,
		Search:       search,
		Seed:         config.Seed + 20_000 + int64(round),
		Progress:     childProgress(progress, "eval-base"),
		Label:        "baseline",
	})
}

// decidePromotion applies the head-to-head promotion rule.
func decidePromotion(best *RunPointer, summary MatchSummary, threshold float64, failedPromotions int) PromotionResult {
	if best == nil {
		return PromotionResult{
			Promoted:         true,
			Threshold:        threshold,
			NonDrawWinRate:   1,
			FailedPromotions: 0,
		}
	}
	nonDraw := summary.player1NonDrawWinRate()
	return PromotionResult{
		Promoted:         nonDraw >= threshold,
		Threshold:        threshold,
		NonDrawWinRate:   nonDraw,
		FailedPromotions: failedPromotions,
	}
}

// pickExperimentConfig chooses one candidate config for the next round.
func pickExperimentConfig(config AutoTrainConfig, history []ExperimentSummary, round int) (string, ExperimentConfig) {
	rng := rand.New(rand.NewSource(config.Seed + int64(round)))
	base := config.BaseExperiment.normalized()
	switch config.SearchMode {
	case "random":
		return "random", randomExperimentConfig(base, rng)
	case "evolve":
		if len(history) == 0 {
			return "random", randomExperimentConfig(base, rng)
		}
		return "evolve", evolveExperimentConfig(base, history, config.TopK, rng)
	default:
		if len(history) < config.WarmupRounds {
			return "random", randomExperimentConfig(base, rng)
		}
		if len(history) == 0 {
			return "random", randomExperimentConfig(base, rng)
		}
		return "evolve", evolveExperimentConfig(base, history, config.TopK, rng)
	}
}

// randomExperimentConfig samples one candidate from bounded choices around the base settings.
func randomExperimentConfig(base ExperimentConfig, rng *rand.Rand) ExperimentConfig {
	hiddenChoices := hiddenChoiceSet(base.Hidden)
	epochChoices := intChoiceSet(base.Epochs, 1)
	lrChoices := floatChoiceSet(base.LearningRate)
	gameChoices := intChoiceSet(base.SelfPlayGames, 20)
	simulationChoices := intChoiceSet(base.Simulations, 16)

	return ExperimentConfig{
		Hidden:        append([]int(nil), hiddenChoices[rng.Intn(len(hiddenChoices))]...),
		Epochs:        epochChoices[rng.Intn(len(epochChoices))],
		LearningRate:  lrChoices[rng.Intn(len(lrChoices))],
		SelfPlayGames: gameChoices[rng.Intn(len(gameChoices))],
		Simulations:   simulationChoices[rng.Intn(len(simulationChoices))],
	}.normalized()
}

// evolveExperimentConfig mutates one of the top recent configs.
func evolveExperimentConfig(base ExperimentConfig, history []ExperimentSummary, topK int, rng *rand.Rand) ExperimentConfig {
	candidates := topExperiments(history, topK)
	parent := candidates[rng.Intn(len(candidates))].Config.normalized()
	child := parent

	mutations := 1 + rng.Intn(2)
	for step := 0; step < mutations; step++ {
		switch rng.Intn(5) {
		case 0:
			hiddenChoices := hiddenChoiceSet(base.Hidden)
			child.Hidden = append([]int(nil), hiddenChoices[rng.Intn(len(hiddenChoices))]...)
		case 1:
			choices := intChoiceSet(base.Epochs, 1)
			child.Epochs = choices[rng.Intn(len(choices))]
		case 2:
			choices := floatChoiceSet(base.LearningRate)
			child.LearningRate = choices[rng.Intn(len(choices))]
		case 3:
			choices := intChoiceSet(base.SelfPlayGames, 20)
			child.SelfPlayGames = choices[rng.Intn(len(choices))]
		case 4:
			choices := intChoiceSet(base.Simulations, 16)
			child.Simulations = choices[rng.Intn(len(choices))]
		}
	}
	return child.normalized()
}

// topExperiments sorts history by experiment score and returns the best few entries.
func topExperiments(history []ExperimentSummary, topK int) []ExperimentSummary {
	if len(history) == 0 {
		return nil
	}
	sorted := append([]ExperimentSummary(nil), history...)
	sort.Slice(sorted, func(i, j int) bool {
		if sorted[i].Score == sorted[j].Score {
			return sorted[i].Round > sorted[j].Round
		}
		return sorted[i].Score > sorted[j].Score
	})
	if topK > len(sorted) {
		topK = len(sorted)
	}
	return sorted[:topK]
}

// scoreExperiment prefers candidates that beat the best model and still beat the baseline.
func scoreExperiment(vsBest, vsBaseline MatchSummary, noBest bool) float64 {
	if noBest {
		return vsBaseline.ScoreRate
	}
	return vsBest.ScoreRate + 0.25*vsBaseline.ScoreRate
}

// hiddenChoiceSet returns a small, readable architecture search space around one seed shape.
func hiddenChoiceSet(base []int) [][]int {
	if len(base) == 0 {
		base = []int{64, 64}
	}
	seen := map[string]bool{}
	add := func(list *[][]int, value []int) {
		normalized := normalizeHidden(value)
		key := fmt.Sprint(normalized)
		if seen[key] {
			return
		}
		seen[key] = true
		*list = append(*list, normalized)
	}

	out := make([][]int, 0, 5)
	add(&out, base)

	smaller := make([]int, len(base))
	larger := make([]int, len(base))
	for i, width := range base {
		smaller[i] = max(16, width/2)
		larger[i] = width * 2
	}
	add(&out, smaller)
	add(&out, larger)
	if len(base) > 1 {
		add(&out, base[:len(base)-1])
	}
	extra := append(append([]int(nil), base...), max(16, base[len(base)-1]/2))
	add(&out, extra)
	return out
}

// intChoiceSet returns a bounded search space around one integer default.
func intChoiceSet(base, minimum int) []int {
	base = max(minimum, base)
	values := []int{max(minimum, base/2), base, max(minimum, base+(base/2))}
	return uniqueInts(values)
}

// floatChoiceSet returns a bounded learning-rate search space around one default.
func floatChoiceSet(base float64) []float64 {
	if base <= 0 {
		base = 0.02
	}
	values := []float64{base / 4, base / 2, base, base * 2}
	out := make([]float64, 0, len(values))
	seen := map[string]bool{}
	for _, value := range values {
		value = math.Max(0.001, math.Min(value, 0.2))
		key := fmt.Sprintf("%.5f", value)
		if seen[key] {
			continue
		}
		seen[key] = true
		out = append(out, value)
	}
	return out
}

// normalizeHidden removes invalid widths and copies the slice.
func normalizeHidden(hidden []int) []int {
	out := make([]int, 0, len(hidden))
	for _, width := range hidden {
		if width > 0 {
			out = append(out, width)
		}
	}
	if len(out) == 0 {
		return []int{64, 64}
	}
	return out
}

// uniqueInts keeps one copy of each integer in insertion order.
func uniqueInts(values []int) []int {
	out := make([]int, 0, len(values))
	seen := map[int]bool{}
	for _, value := range values {
		if seen[value] {
			continue
		}
		seen[value] = true
		out = append(out, value)
	}
	return out
}

// trailingFailedPromotions counts the latest consecutive non-promotions.
func trailingFailedPromotions(history []ExperimentSummary) int {
	count := 0
	for index := len(history) - 1; index >= 0; index-- {
		if history[index].Promotion.Promoted {
			break
		}
		count++
	}
	return count
}

// loadBestModel loads the current champion checkpoint when one exists.
func loadBestModel(best *RunPointer) (*DenseModel, error) {
	if best == nil || best.ModelPath == "" {
		return nil, nil
	}
	return LoadDenseModel(best.ModelPath)
}

// loadExperimentHistory reads the JSONL history file when it exists.
func loadExperimentHistory(path string) ([]ExperimentSummary, error) {
	file, err := os.Open(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	defer func() { _ = file.Close() }()

	decoder := json.NewDecoder(file)
	history := make([]ExperimentSummary, 0)
	for {
		var summary ExperimentSummary
		if err := decoder.Decode(&summary); err != nil {
			if errors.Is(err, io.EOF) {
				break
			}
			return nil, err
		}
		history = append(history, summary)
	}
	return history, nil
}

// appendJSONLine appends one JSON object plus newline to the target path.
func appendJSONLine(path string, value any) error {
	file, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o600)
	if err != nil {
		return err
	}
	defer func() { _ = file.Close() }()
	encoder := json.NewEncoder(file)
	return encoder.Encode(value)
}

// writeJSONFile writes one JSON file with indentation for easier inspection.
func writeJSONFile(path string, value any) error {
	data, err := json.MarshalIndent(value, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o600)
}

// loadRunPointer reads a pointer file when it exists.
func loadRunPointer(path string) (*RunPointer, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	var pointer RunPointer
	if err := json.Unmarshal(data, &pointer); err != nil {
		return nil, err
	}
	return &pointer, nil
}

// latestPointer builds the latest pointer from in-memory history.
func latestPointer(history []ExperimentSummary) *RunPointer {
	if len(history) == 0 {
		return nil
	}
	last := history[len(history)-1]
	return &RunPointer{
		RunID:       last.RunID,
		Round:       last.Round,
		ModelPath:   last.ModelPath,
		SummaryPath: filepath.Join(filepath.Dir(last.ModelPath), "summary.json"),
	}
}

// childProgress creates one labeled progress reporter that writes to the same stream.
func childProgress(parent *Progress, label string) *Progress {
	if parent == nil {
		return nil
	}
	child := NewProgress(parent.Command+"-"+label, parent.Writer, parent.Quiet, parent.Verbose)
	return child
}
