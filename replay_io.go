package connect4

import (
	"bufio"
	"encoding/json"
	"errors"
	"io"
	"os"
)

func WriteTrainingSamples(w io.Writer, samples []TrainingSample) error {
	encoder := json.NewEncoder(w)
	for _, sample := range samples {
		if err := encoder.Encode(sample); err != nil {
			return err
		}
	}
	return nil
}

func ReadTrainingSamples(r io.Reader) ([]TrainingSample, error) {
	scanner := bufio.NewScanner(r)
	samples := make([]TrainingSample, 0)
	for scanner.Scan() {
		var sample TrainingSample
		if err := json.Unmarshal(scanner.Bytes(), &sample); err != nil {
			return nil, err
		}
		samples = append(samples, sample)
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	return samples, nil
}

func WriteTrainingSamplesFile(path string, samples []TrainingSample) error {
	file, err := os.Create(path)
	if err != nil {
		return err
	}
	defer func() { _ = file.Close() }()
	return WriteTrainingSamples(file, samples)
}

func AppendTrainingSamplesFile(path string, samples []TrainingSample) error {
	file, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600)
	if err != nil {
		return err
	}
	defer func() { _ = file.Close() }()
	return WriteTrainingSamples(file, samples)
}

func ReadTrainingSamplesFile(path string) ([]TrainingSample, error) {
	file, err := os.Open(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, ErrReplayEmpty
		}
		return nil, err
	}
	defer func() { _ = file.Close() }()
	return ReadTrainingSamples(file)
}
