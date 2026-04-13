package connect4

import "context"

type EvaluatorBuilder interface {
	Build(ctx context.Context) (PolicyEvaluator, error)
}

type TrainingLoopConfig struct {
	Iterations                int
	SelfPlayGamesPerIteration int
	TrainingBatchesPerRound   int
	BatchSize                 int
}

func DefaultTrainingLoopConfig() TrainingLoopConfig {
	return TrainingLoopConfig{
		Iterations:                1,
		SelfPlayGamesPerIteration: 1,
		TrainingBatchesPerRound:   1,
		BatchSize:                 32,
	}
}

func (c TrainingLoopConfig) normalized() TrainingLoopConfig {
	out := c
	if out.Iterations <= 0 {
		out.Iterations = 1
	}
	if out.SelfPlayGamesPerIteration <= 0 {
		out.SelfPlayGamesPerIteration = 1
	}
	if out.TrainingBatchesPerRound <= 0 {
		out.TrainingBatchesPerRound = 1
	}
	if out.BatchSize <= 0 {
		out.BatchSize = 32
	}
	return out
}

type TrainingLoop struct {
	Runner          *SelfPlayRunner
	Replay          ReplayBuffer
	Trainer         Trainer
	EvaluatorSource EvaluatorBuilder
	Config          TrainingLoopConfig
}

func (l *TrainingLoop) Run(ctx context.Context) error {
	if l.Runner == nil || l.Replay == nil || l.Trainer == nil {
		return ErrNoAgent
	}
	config := l.Config.normalized()

	for iteration := 0; iteration < config.Iterations; iteration++ {
		for game := 0; game < config.SelfPlayGamesPerIteration; game++ {
			episode, err := l.Runner.PlayEpisode(ctx)
			if err != nil {
				return err
			}
			if err := l.Replay.Add(episode.Samples); err != nil {
				return err
			}
		}

		for batch := 0; batch < config.TrainingBatchesPerRound; batch++ {
			samples, err := l.Replay.Sample(config.BatchSize)
			if err != nil {
				return err
			}
			if err := l.Trainer.Train(ctx, samples); err != nil {
				return err
			}
		}

		if l.EvaluatorSource != nil {
			evaluator, err := l.EvaluatorSource.Build(ctx)
			if err != nil {
				return err
			}
			l.Runner.Agent.Evaluator = evaluator
		}
	}

	return nil
}
