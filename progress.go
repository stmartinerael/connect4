package main

import (
	"fmt"
	"io"
	"time"
)

const progressInterval = 100 * time.Millisecond

// Progress prints human-readable progress updates for one command.
type Progress struct {
	Command string
	Writer  io.Writer
	Quiet   bool
	Verbose bool
	started time.Time
	last    time.Time
}

// NewProgress creates a progress reporter with startup timing initialized.
func NewProgress(command string, writer io.Writer, quiet, verbose bool) *Progress {
	now := time.Now()
	return &Progress{
		Command: command,
		Writer:  writer,
		Quiet:   quiet,
		Verbose: verbose,
		started: now,
		last:    now.Add(-progressInterval),
	}
}

// Startf prints the first progress line for a command.
func (p *Progress) Startf(format string, args ...any) {
	p.write(true, format, args...)
}

// Maybef prints a periodic progress line when enough time has passed.
func (p *Progress) Maybef(format string, args ...any) {
	if p == nil || p.Writer == nil || p.Quiet {
		return
	}
	if p.Verbose || time.Since(p.last) >= progressInterval {
		p.write(false, format, args...)
	}
}

// Finalf prints a final summary line even in quiet mode.
func (p *Progress) Finalf(format string, args ...any) {
	p.write(true, format, args...)
}

// write is the common formatter behind startup, periodic, and final messages.
func (p *Progress) write(force bool, format string, args ...any) {
	if p == nil || p.Writer == nil {
		return
	}
	if p.Quiet && !force {
		return
	}
	line := fmt.Sprintf(format, args...)
	elapsed := time.Since(p.started).Seconds()
	fmt.Fprintf(p.Writer, "%s %.3fs %s\n", p.Command+":", elapsed, line)
	p.last = time.Now()
}
