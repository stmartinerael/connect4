SHELL := /bin/bash

GO ?= go
GOCACHE ?= $(CURDIR)/.gocache
ARTIFACTS_DIR ?= artifacts
CALLGRAPH_DIR := $(ARTIFACTS_DIR)/callgraph
CALLGRAPH_DOT := $(CALLGRAPH_DIR)/callgraph.dot
CALLGRAPH_SVG := $(CALLGRAPH_DIR)/callgraph.svg
CALLGRAPH_HTML := $(CALLGRAPH_DIR)/index.html

.PHONY: help fmt test vet coverage run play selfplay train eval predict autotrain callgraph callgraph-open clean

help:
	@echo "Useful targets:"
	@echo "  make fmt            Format Go files"
	@echo "  make test           Run the test suite"
	@echo "  make vet            Run go vet"
	@echo "  make coverage       Write cover.out and print function coverage"
	@echo "  make run            Show CLI help"
	@echo "  make selfplay       Generate replay samples with defaults"
	@echo "  make train          Train one model with defaults"
	@echo "  make eval           Evaluate a model against random"
	@echo "  make predict        Inspect one position with the default model"
	@echo "  make autotrain      Run the iterative training workflow"
	@echo "  make callgraph      Build DOT, SVG, and HTML callgraph artifacts"
	@echo "  make callgraph-open Open the generated callgraph HTML in the browser"

fmt:
	GOCACHE=$(GOCACHE) $(GO)fmt ./...

test:
	GOCACHE=$(GOCACHE) $(GO) test ./...

vet:
	GOCACHE=$(GOCACHE) $(GO) vet ./...

coverage:
	GOCACHE=$(GOCACHE) $(GO) test -coverprofile=cover.out ./...
	$(GO) tool cover -func=cover.out

run:
	GOCACHE=$(GOCACHE) $(GO) run . help

play:
	GOCACHE=$(GOCACHE) $(GO) run . play -player1 human -player2 random

selfplay:
	mkdir -p $(ARTIFACTS_DIR)
	GOCACHE=$(GOCACHE) $(GO) run . selfplay -out $(ARTIFACTS_DIR)/selfplay.jsonl -games 20 -simulations 64 -seed 1

train:
	mkdir -p $(ARTIFACTS_DIR)
	GOCACHE=$(GOCACHE) $(GO) run . train -replay $(ARTIFACTS_DIR)/selfplay.jsonl -out $(ARTIFACTS_DIR)/model.json -epochs 5 -hidden 64,64 -lr 0.02 -seed 1

eval:
	GOCACHE=$(GOCACHE) $(GO) run . eval -player1 mcts -player2 random -model1 $(ARTIFACTS_DIR)/model.json -games 20 -simulations 64 -seed 1

predict:
	GOCACHE=$(GOCACHE) $(GO) run . predict -model $(ARTIFACTS_DIR)/model.json -moves "3,3,2,4"

autotrain:
	mkdir -p $(ARTIFACTS_DIR)
	GOCACHE=$(GOCACHE) $(GO) run . autotrain -artifacts $(ARTIFACTS_DIR) -rounds 10 -max-failed-promotions 3 -eval-games 40 -baseline-games 20 -warmup-rounds 5 -top-k 3 -games-per-round 200 -simulations 128 -epochs 5 -hidden 64,64 -lr 0.02 -seed 1

callgraph:
	mkdir -p $(CALLGRAPH_DIR)
	GOCACHE=$(GOCACHE) $(GO) run ./tools/callgraph -dir . -out $(CALLGRAPH_DOT) -html $(CALLGRAPH_HTML) -svg-name $(notdir $(CALLGRAPH_SVG))
	dot -Tsvg $(CALLGRAPH_DOT) -o $(CALLGRAPH_SVG)
	@echo "Callgraph files:"
	@echo "  $(CALLGRAPH_DOT)"
	@echo "  $(CALLGRAPH_SVG)"
	@echo "  $(CALLGRAPH_HTML)"

callgraph-open: callgraph
	xdg-open $(CALLGRAPH_HTML)

clean:
	rm -rf $(ARTIFACTS_DIR) cover.out
