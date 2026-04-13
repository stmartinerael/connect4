package connect4

import (
	"context"
	"math/rand"
)

type ReplayBuffer interface {
	Add(samples []TrainingSample) error
	Sample(batchSize int) ([]TrainingSample, error)
	Len() int
}

type InMemoryReplayBuffer struct {
	capacity int
	rng      *rand.Rand
	samples  []TrainingSample
	next     int
	full     bool
}

func NewInMemoryReplayBuffer(capacity int, rng *rand.Rand) *InMemoryReplayBuffer {
	if capacity <= 0 {
		capacity = 1024
	}
	if rng == nil {
		rng = rand.New(rand.NewSource(1))
	}
	return &InMemoryReplayBuffer{
		capacity: capacity,
		rng:      rng,
		samples:  make([]TrainingSample, 0, capacity),
	}
}

func (b *InMemoryReplayBuffer) Add(samples []TrainingSample) error {
	for _, sample := range samples {
		if len(b.samples) < b.capacity {
			b.samples = append(b.samples, sample)
			continue
		}
		b.samples[b.next] = sample
		b.next = (b.next + 1) % b.capacity
		b.full = true
	}
	return nil
}

func (b *InMemoryReplayBuffer) Sample(batchSize int) ([]TrainingSample, error) {
	if len(b.samples) == 0 {
		return nil, ErrReplayEmpty
	}
	if batchSize <= 0 || batchSize > len(b.samples) {
		batchSize = len(b.samples)
	}
	out := make([]TrainingSample, batchSize)
	for i := 0; i < batchSize; i++ {
		out[i] = b.samples[b.rng.Intn(len(b.samples))]
	}
	return out, nil
}

func (b *InMemoryReplayBuffer) Len() int {
	return len(b.samples)
}

type Trainer interface {
	Train(ctx context.Context, batch []TrainingSample) error
}
