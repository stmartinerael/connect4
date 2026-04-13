package connect4

import (
	"context"
	"math"
	"math/rand"
)

type SearchResult struct {
	Policy [Columns]float64
	Value  float64
	Visits [Columns]int
}

type MCTSConfig struct {
	Simulations        int
	PUCT               float64
	EnableRootNoise    bool
	RootDirichletAlpha float64
	RootNoiseFraction  float64
	StochasticUntilPly int
	Random             *rand.Rand
}

func DefaultMCTSConfig() MCTSConfig {
	return MCTSConfig{
		Simulations:        128,
		PUCT:               1.25,
		EnableRootNoise:    true,
		RootDirichletAlpha: 0.3,
		RootNoiseFraction:  0.25,
		StochasticUntilPly: 10,
		Random:             rand.New(rand.NewSource(1)),
	}
}

func (c MCTSConfig) normalized() MCTSConfig {
	out := c
	if out.Simulations <= 0 {
		out.Simulations = 128
	}
	if out.PUCT <= 0 {
		out.PUCT = 1.25
	}
	if out.RootDirichletAlpha <= 0 {
		out.RootDirichletAlpha = 0.3
	}
	if out.RootNoiseFraction < 0 || out.RootNoiseFraction > 1 {
		out.RootNoiseFraction = 0.25
	}
	if out.StochasticUntilPly < 0 {
		out.StochasticUntilPly = 10
	}
	if out.Random == nil {
		out.Random = rand.New(rand.NewSource(1))
	}
	return out
}

type MCTSAgent struct {
	Evaluator PolicyEvaluator
	Config    MCTSConfig
}

func (a *MCTSAgent) SelectMove(ctx context.Context, view GameView) (int, error) {
	result, err := a.Search(ctx, boardFromPosition(view.Position))
	if err != nil {
		return 0, err
	}
	config := a.Config.normalized()
	stochastic := view.Position.MoveCount() < config.StochasticUntilPly
	return samplePolicy(result.Policy, view.Position.LegalMoveMask(), config.Random, stochastic)
}

func (a *MCTSAgent) Search(ctx context.Context, root Board) (SearchResult, error) {
	if a.Evaluator == nil {
		return SearchResult{}, ErrNoAgent
	}
	config := a.Config.normalized()

	if root.IsTerminal() {
		return SearchResult{
			Value: OutcomeReward(root.NextPlayer(), root.Result()),
		}, nil
	}

	rootNode := &mctsNode{state: root}
	for i := 0; i < config.Simulations; i++ {
		if err := ctx.Err(); err != nil {
			return SearchResult{}, err
		}
		if _, err := a.simulate(ctx, rootNode, true, config); err != nil {
			return SearchResult{}, err
		}
	}

	return rootNode.searchResult(), nil
}

func (a *MCTSAgent) simulate(ctx context.Context, node *mctsNode, isRoot bool, config MCTSConfig) (float64, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}

	if node.state.IsTerminal() {
		return OutcomeReward(node.state.NextPlayer(), node.state.Result()), nil
	}

	if !node.expanded {
		evaluation, err := a.Evaluator.Evaluate(ctx, node.state, node.state.NextPlayer())
		if err != nil {
			return 0, err
		}
		node.expand(evaluation.Policy, config, isRoot)
		return evaluation.Value, nil
	}

	action := node.selectAction(config)
	child := node.children[action]
	if child == nil {
		next, _, err := node.state.WithMove(action)
		if err != nil {
			return 0, err
		}
		child = &mctsNode{state: next}
		node.children[action] = child
	}

	childValue, err := a.simulate(ctx, child, false, config)
	if err != nil {
		return 0, err
	}
	value := -childValue
	node.edgeVisits[action]++
	node.edgeValueSum[action] += value
	node.totalVisits++
	return value, nil
}

type mctsNode struct {
	state        Board
	expanded     bool
	priors       [Columns]float64
	edgeVisits   [Columns]int
	edgeValueSum [Columns]float64
	children     [Columns]*mctsNode
	totalVisits  int
}

func (n *mctsNode) expand(policy [Columns]float64, config MCTSConfig, isRoot bool) {
	n.priors = normalizePolicy(policy, n.state.LegalMoveMask())
	if isRoot && config.EnableRootNoise {
		n.priors = applyDirichletNoise(n.priors, n.state.LegalMoveMask(), config)
	}
	n.expanded = true
}

func (n *mctsNode) selectAction(config MCTSConfig) int {
	mask := n.state.LegalMoveMask()
	bestAction := -1
	bestScore := math.Inf(-1)
	rootVisits := float64(n.totalVisits + 1)

	for action := 0; action < Columns; action++ {
		if !mask[action] {
			continue
		}
		q := 0.0
		if n.edgeVisits[action] > 0 {
			q = n.edgeValueSum[action] / float64(n.edgeVisits[action])
		}
		u := config.PUCT * n.priors[action] * math.Sqrt(rootVisits) / float64(1+n.edgeVisits[action])
		score := q + u
		if bestAction == -1 || score > bestScore {
			bestAction = action
			bestScore = score
		}
	}
	return bestAction
}

func (n *mctsNode) searchResult() SearchResult {
	var result SearchResult
	if n.totalVisits == 0 {
		result.Policy = normalizePolicy(result.Policy, n.state.LegalMoveMask())
		return result
	}

	total := float64(n.totalVisits)
	valueSum := 0.0
	for action := 0; action < Columns; action++ {
		result.Visits[action] = n.edgeVisits[action]
		result.Policy[action] = float64(n.edgeVisits[action]) / total
		valueSum += n.edgeValueSum[action]
	}
	result.Value = valueSum / total
	return result
}

func normalizePolicy(policy [Columns]float64, mask [Columns]bool) [Columns]float64 {
	var out [Columns]float64
	total := 0.0
	legalCount := 0
	for action := 0; action < Columns; action++ {
		if !mask[action] {
			continue
		}
		legalCount++
		if policy[action] > 0 {
			out[action] = policy[action]
			total += policy[action]
		}
	}
	if legalCount == 0 {
		return out
	}
	if total == 0 {
		uniform := 1.0 / float64(legalCount)
		for action := 0; action < Columns; action++ {
			if mask[action] {
				out[action] = uniform
			}
		}
		return out
	}
	for action := 0; action < Columns; action++ {
		out[action] /= total
	}
	return out
}

func applyDirichletNoise(policy [Columns]float64, mask [Columns]bool, config MCTSConfig) [Columns]float64 {
	var noisy [Columns]float64
	noise := sampleDirichlet(mask, config.RootDirichletAlpha, config.Random)
	for action := 0; action < Columns; action++ {
		if !mask[action] {
			continue
		}
		noisy[action] = (1-config.RootNoiseFraction)*policy[action] + config.RootNoiseFraction*noise[action]
	}
	return normalizePolicy(noisy, mask)
}

func sampleDirichlet(mask [Columns]bool, alpha float64, rng *rand.Rand) [Columns]float64 {
	var samples [Columns]float64
	total := 0.0
	for action := 0; action < Columns; action++ {
		if !mask[action] {
			continue
		}
		// Exponential sampling gives a practical uniform Dirichlet approximation for alpha=1.
		// For this lightweight scaffold, sharpen/flatten by exponent scaling.
		v := math.Pow(-math.Log(1-rng.Float64()), 1/alpha)
		samples[action] = v
		total += v
	}
	if total == 0 {
		return normalizePolicy(samples, mask)
	}
	for action := 0; action < Columns; action++ {
		samples[action] /= total
	}
	return samples
}

func samplePolicy(policy [Columns]float64, mask [Columns]bool, rng *rand.Rand, stochastic bool) (int, error) {
	if !stochastic {
		bestAction := -1
		bestScore := math.Inf(-1)
		for action := 0; action < Columns; action++ {
			if !mask[action] {
				continue
			}
			if bestAction == -1 || policy[action] > bestScore {
				bestAction = action
				bestScore = policy[action]
			}
		}
		if bestAction == -1 {
			return 0, ErrNoLegalMoves
		}
		return bestAction, nil
	}

	sum := 0.0
	for action := 0; action < Columns; action++ {
		if mask[action] {
			sum += policy[action]
		}
	}
	if sum == 0 {
		return 0, ErrNoLegalMoves
	}
	target := rng.Float64() * sum
	running := 0.0
	for action := 0; action < Columns; action++ {
		if !mask[action] {
			continue
		}
		running += policy[action]
		if target <= running {
			return action, nil
		}
	}
	for action := Columns - 1; action >= 0; action-- {
		if mask[action] {
			return action, nil
		}
	}
	return 0, ErrNoLegalMoves
}

func boardFromPosition(position PositionView) Board {
	if board, ok := position.(Board); ok {
		return board
	}
	var board Board
	board.next = position.NextPlayer()
	board.result = position.Result()
	for row := 0; row < Rows; row++ {
		for column := 0; column < Columns; column++ {
			cell := position.At(row, column)
			board.grid[row][column] = cell
			if cell != NoPlayer {
				board.ply++
				if row+1 > board.heights[column] {
					board.heights[column] = row + 1
				}
			}
		}
	}
	return board
}
