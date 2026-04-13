package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestCallgraphToolGeneratesDOTAndHTML(t *testing.T) {
	tempDir := t.TempDir()
	dotPath := filepath.Join(tempDir, "callgraph.dot")
	htmlPath := filepath.Join(tempDir, "index.html")

	cmd := exec.Command("go", "run", "./tools/callgraph", "-dir", ".", "-out", dotPath, "-html", htmlPath, "-svg-name", "callgraph.svg")
	cmd.Dir = "."
	cmd.Env = append(os.Environ(), "GOCACHE="+filepath.Join(tempDir, "gocache"))
	output, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("callgraph tool error = %v\n%s", err, string(output))
	}

	dotData, err := os.ReadFile(dotPath)
	if err != nil {
		t.Fatalf("ReadFile dot error = %v", err)
	}
	if !strings.Contains(string(dotData), "\"run\" -> \"runAutoTrainCommand\"") {
		t.Fatalf("expected run -> runAutoTrainCommand edge in DOT output")
	}

	htmlData, err := os.ReadFile(htmlPath)
	if err != nil {
		t.Fatalf("ReadFile html error = %v", err)
	}
	if !strings.Contains(string(htmlData), "callgraph.svg") {
		t.Fatalf("expected HTML wrapper to reference callgraph.svg")
	}
	if !strings.Contains(string(htmlData), "Module map") || !strings.Contains(string(htmlData), "Focus module") {
		t.Fatalf("expected interactive module explorer in HTML output")
	}
}
