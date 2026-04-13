package main

import (
	"context"
	"math"
	"math/rand"
)

// SearchConfig controls Monte Carlo tree search.
type SearchConfig struct {
	Simulations        int
	PUCT               float64
	EnableRootNoise    bool
	RootDirichletAlpha float64
	RootNoiseFraction  float64
	StochasticUntilPly int
	Random             *rand.Rand
}

// SearchResult holds the root policy, value, and visit counts from one search.
type SearchResult struct {
	Policy [Columns]float64
	Value  float64
	Visits [Columns]int
}

// defaultSearchConfig returns the default search settings used by the CLI.
func defaultSearchConfig() SearchConfig {
	return SearchConfig{
		Simulations:        128,
		PUCT:               1.25,
		EnableRootNoise:    false,
		RootDirichletAlpha: 0.3,
		RootNoiseFraction:  0.25,
		StochasticUntilPly: 10,
		Random:             rand.New(rand.NewSource(1)),
	}
}

// normalized fills in any missing search settings.
func (c SearchConfig) normalized() SearchConfig {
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

// searchPosition runs MCTS from one root board and returns the root statistics.
func searchPosition(ctx context.Context, root Board, model *DenseModel, config SearchConfig, progress *Progress, progressLabel string) (SearchResult, error) {
	config = config.normalized()
	if progressLabel == "" {
		progressLabel = "search"
	}
	if root.IsTerminal() {
		return SearchResult{
			Value: outcomeValue(root.NextPlayer(), root.Result()),
		}, nil
	}

	node := &searchNode{state: root}
	for i := 0; i < config.Simulations; i++ {
		if err := ctx.Err(); err != nil {
			return SearchResult{}, err
		}
		if progress != nil {
			progress.Maybef("%s %d/%d", progressLabel, i+1, config.Simulations)
		}
		if _, err := simulate(ctx, node, model, config, true); err != nil {
			return SearchResult{}, err
		}
	}

	return node.result(), nil
}

// searchNode stores one tree node and the statistics below it.
type searchNode struct {
	state        Board
	expanded     bool
	priors       [Columns]float64
	edgeVisits   [Columns]int
	edgeValueSum [Columns]float64
	children     [Columns]*searchNode
	totalVisits  int
}

// simulate performs one selection, expansion, and backup pass.
func simulate(ctx context.Context, node *searchNode, model *DenseModel, config SearchConfig, isRoot bool) (float64, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	if node.state.IsTerminal() {
		return outcomeValue(node.state.NextPlayer(), node.state.Result()), nil
	}
	if !node.expanded {
		return expandLeaf(node, model, config, isRoot)
	}

	action := node.selectAction(config)
	child, err := ensureChild(node, action)
	if err != nil {
		return 0, err
	}

	childValue, err := simulate(ctx, child, model, config, false)
	if err != nil {
		return 0, err
	}
	return backupEdge(node, action, childValue), nil
}

// expandLeaf evaluates a new node and seeds its priors.
func expandLeaf(node *searchNode, model *DenseModel, config SearchConfig, isRoot bool) (float64, error) {
	prediction, err := predictBoard(model, node.state, node.state.NextPlayer())
	if err != nil {
		return 0, err
	}
	node.priors = normalizePolicy(prediction.Policy, node.state.LegalMoveMask())
	if isRoot && config.EnableRootNoise {
		node.priors = applyDirichletNoise(node.priors, node.state.LegalMoveMask(), config)
	}
	node.expanded = true
	return prediction.Value, nil
}

// ensureChild creates the child node for one action the first time it is needed.
func ensureChild(node *searchNode, action int) (*searchNode, error) {
	child := node.children[action]
	if child != nil {
		return child, nil
	}
	next, _, err := node.state.WithMove(action)
	if err != nil {
		return nil, err
	}
	child = &searchNode{state: next}
	node.children[action] = child
	return child, nil
}

// backupEdge inverts the child value and updates the parent edge statistics.
func backupEdge(node *searchNode, action int, childValue float64) float64 {
	value := -childValue
	node.edgeVisits[action]++
	node.edgeValueSum[action] += value
	node.totalVisits++
	return value
}

// selectAction chooses the next edge with the PUCT rule.
func (n *searchNode) selectAction(config SearchConfig) int {
	mask := n.state.LegalMoveMask()
	bestAction := -1
	bestScore := math.Inf(-1)
	parentVisits := float64(n.totalVisits + 1)
	for action := 0; action < Columns; action++ {
		if !mask[action] {
			continue
		}
		q := 0.0
		if n.edgeVisits[action] > 0 {
			q = n.edgeValueSum[action] / float64(n.edgeVisits[action])
		}
		u := config.PUCT * n.priors[action] * math.Sqrt(parentVisits) / float64(1+n.edgeVisits[action])
		score := q + u
		if bestAction == -1 || score > bestScore {
			bestAction = action
			bestScore = score
		}
	}
	return bestAction
}

// result converts root visit statistics into a final search result.
func (n *searchNode) result() SearchResult {
	var out SearchResult
	if n.totalVisits == 0 {
		out.Policy = normalizePolicy(out.Policy, n.state.LegalMoveMask())
		return out
	}

	total := float64(n.totalVisits)
	valueSum := 0.0
	for action := 0; action < Columns; action++ {
		out.Visits[action] = n.edgeVisits[action]
		out.Policy[action] = float64(n.edgeVisits[action]) / total
		valueSum += n.edgeValueSum[action]
	}
	out.Value = valueSum / total
	return out
}

// normalizePolicy removes illegal mass and renormalizes the legal actions.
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

// applyDirichletNoise mixes exploration noise into the root policy.
func applyDirichletNoise(policy [Columns]float64, mask [Columns]bool, config SearchConfig) [Columns]float64 {
	noise := sampleDirichlet(mask, config.RootDirichletAlpha, config.Random)
	var out [Columns]float64
	for action := 0; action < Columns; action++ {
		if !mask[action] {
			continue
		}
		out[action] = (1-config.RootNoiseFraction)*policy[action] + config.RootNoiseFraction*noise[action]
	}
	return normalizePolicy(out, mask)
}

// sampleDirichlet samples one sparse exploration distribution over legal moves.
func sampleDirichlet(mask [Columns]bool, alpha float64, rng *rand.Rand) [Columns]float64 {
	var out [Columns]float64
	total := 0.0
	for action := 0; action < Columns; action++ {
		if !mask[action] {
			continue
		}
		value := math.Pow(-math.Log(1-rng.Float64()), 1/alpha)
		out[action] = value
		total += value
	}
	if total == 0 {
		return normalizePolicy(out, mask)
	}
	for action := range out {
		out[action] /= total
	}
	return out
}

// chooseAction picks one move greedily or stochastically from a legal policy.
func chooseAction(policy [Columns]float64, mask [Columns]bool, rng *rand.Rand, stochastic bool) (int, error) {
	if rng == nil {
		rng = rand.New(rand.NewSource(1))
	}

	best := -1
	bestScore := math.Inf(-1)
	if !stochastic {
		for action, score := range policy {
			if !mask[action] {
				continue
			}
			if best == -1 || score > bestScore {
				best = action
				bestScore = score
			}
		}
		if best == -1 {
			return 0, ErrNoLegalMoves
		}
		return best, nil
	}

	total := 0.0
	for action, score := range policy {
		if mask[action] && score > 0 {
			total += score
		}
	}
	if total == 0 {
		return chooseAction(policy, mask, rng, false)
	}

	target := rng.Float64() * total
	running := 0.0
	for action, score := range policy {
		if !mask[action] || score <= 0 {
			continue
		}
		running += score
		if target <= running {
			return action, nil
		}
	}
	return chooseAction(policy, mask, rng, false)
}

// outcomeValue maps a finished result to the perspective player's value target.
func outcomeValue(perspective Player, result Result) float64 {
	switch result.Status {
	case StatusWon:
		if result.Winner == perspective {
			return 1
		}
		if result.Winner == NoPlayer {
			return 0
		}
		return -1
	case StatusDraw:
		return 0
	default:
		return 0
	}
}
