package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"go/ast"
	"go/importer"
	"go/parser"
	"go/printer"
	"go/token"
	"go/types"
	"html/template"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// FunctionNode is one local function or method in the package.
type FunctionNode struct {
	Key    string `json:"key"`
	Label  string `json:"label"`
	File   string `json:"file"`
	Module string `json:"module"`
}

// GraphEdge is one caller-to-callee relation inside the package.
type GraphEdge struct {
	Source       string `json:"source"`
	Target       string `json:"target"`
	SourceModule string `json:"source_module"`
	TargetModule string `json:"target_module"`
}

// ModuleSummary stores one logical module and its local function count.
type ModuleSummary struct {
	Name          string `json:"name"`
	FunctionCount int    `json:"function_count"`
}

// ModuleEdge stores the number of function-to-function edges between two modules.
type ModuleEdge struct {
	Source string `json:"source"`
	Target string `json:"target"`
	Count  int    `json:"count"`
}

// InteractiveData is the JSON payload embedded in the HTML explorer.
type InteractiveData struct {
	Modules     []ModuleSummary `json:"modules"`
	Nodes       []FunctionNode  `json:"nodes"`
	Edges       []GraphEdge     `json:"edges"`
	ModuleEdges []ModuleEdge    `json:"module_edges"`
}

// CallGraph contains the collected local functions and edges between them.
type CallGraph struct {
	NodesByKey    map[string]FunctionNode
	NodesByModule map[string][]FunctionNode
	Edges         map[string]map[string]bool
}

func main() {
	dir := flag.String("dir", ".", "directory containing the Go package to analyze")
	out := flag.String("out", "", "path to write the DOT callgraph")
	htmlOut := flag.String("html", "", "path to write an interactive HTML callgraph")
	svgName := flag.String("svg-name", "callgraph.svg", "SVG filename linked from the HTML viewer")
	includeTests := flag.Bool("tests", false, "include *_test.go files")
	flag.Parse()

	if *out == "" {
		fmt.Fprintln(os.Stderr, "missing required -out path")
		os.Exit(1)
	}

	graph, err := buildGraph(*dir, *includeTests)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}

	if err := os.MkdirAll(filepath.Dir(*out), 0o755); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	if err := os.WriteFile(*out, []byte(renderDOT(graph)), 0o600); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}

	if *htmlOut != "" {
		if err := os.MkdirAll(filepath.Dir(*htmlOut), 0o755); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		if err := os.WriteFile(*htmlOut, []byte(renderHTML(graph, *svgName)), 0o600); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
	}
}

func buildGraph(dir string, includeTests bool) (CallGraph, error) {
	fset := token.NewFileSet()
	pkgs, err := parser.ParseDir(fset, dir, func(info os.FileInfo) bool {
		name := info.Name()
		if !strings.HasSuffix(name, ".go") {
			return false
		}
		if !includeTests && strings.HasSuffix(name, "_test.go") {
			return false
		}
		return true
	}, parser.ParseComments)
	if err != nil {
		return CallGraph{}, err
	}

	if len(pkgs) == 0 {
		return CallGraph{}, fmt.Errorf("no Go package found in %s", dir)
	}

	var pkgAST *ast.Package
	for _, pkg := range pkgs {
		pkgAST = pkg
		break
	}

	files := make([]*ast.File, 0, len(pkgAST.Files))
	nodesByPos := map[token.Pos]FunctionNode{}
	nodesByKey := map[string]FunctionNode{}
	nodesByModule := map[string][]FunctionNode{}
	for _, file := range pkgAST.Files {
		files = append(files, file)
		for _, decl := range file.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if !ok || fn.Name == nil {
				continue
			}
			sourceFile := filepath.Base(fset.Position(fn.Pos()).Filename)
			node := FunctionNode{
				Key:    functionKey(fn),
				Label:  functionLabel(fn),
				File:   sourceFile,
				Module: moduleForFile(sourceFile),
			}
			nodesByPos[fn.Name.Pos()] = node
			nodesByKey[node.Key] = node
			nodesByModule[node.Module] = append(nodesByModule[node.Module], node)
		}
	}

	info := &types.Info{
		Defs:       map[*ast.Ident]types.Object{},
		Uses:       map[*ast.Ident]types.Object{},
		Selections: map[*ast.SelectorExpr]*types.Selection{},
	}
	cfg := &types.Config{
		Importer: importer.Default(),
		Error:    func(err error) {},
	}
	pkgTypes, _ := cfg.Check(filepath.Base(dir), fset, files, info)

	graph := CallGraph{
		NodesByKey:    nodesByKey,
		NodesByModule: nodesByModule,
		Edges:         map[string]map[string]bool{},
	}
	for module := range graph.NodesByModule {
		sort.Slice(graph.NodesByModule[module], func(i, j int) bool {
			return graph.NodesByModule[module][i].Label < graph.NodesByModule[module][j].Label
		})
	}

	for _, file := range files {
		for _, decl := range file.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if !ok || fn.Body == nil {
				continue
			}
			source := nodesByPos[fn.Name.Pos()]
			ast.Inspect(fn.Body, func(n ast.Node) bool {
				call, ok := n.(*ast.CallExpr)
				if !ok {
					return true
				}
				target, ok := resolveCall(call, info, nodesByKey, pkgTypes)
				if !ok || target.Key == source.Key {
					return true
				}
				if graph.Edges[source.Key] == nil {
					graph.Edges[source.Key] = map[string]bool{}
				}
				graph.Edges[source.Key][target.Key] = true
				return true
			})
		}
	}

	return graph, nil
}

func resolveCall(call *ast.CallExpr, info *types.Info, nodesByKey map[string]FunctionNode, pkg *types.Package) (FunctionNode, bool) {
	switch fun := call.Fun.(type) {
	case *ast.Ident:
		obj := info.Uses[fun]
		if fn, ok := functionNodeForObject(obj, nodesByKey, pkg); ok {
			return fn, true
		}
	case *ast.SelectorExpr:
		if selection, ok := info.Selections[fun]; ok {
			if fn, ok := functionNodeForObject(selection.Obj(), nodesByKey, pkg); ok {
				return fn, true
			}
			return FunctionNode{}, false
		}
		if obj := info.Uses[fun.Sel]; obj != nil {
			if fn, ok := functionNodeForObject(obj, nodesByKey, pkg); ok {
				return fn, true
			}
		}
	}
	return FunctionNode{}, false
}

func functionNodeForObject(obj types.Object, nodesByKey map[string]FunctionNode, pkg *types.Package) (FunctionNode, bool) {
	fn, ok := obj.(*types.Func)
	if !ok || fn.Pkg() == nil || pkg == nil || fn.Pkg().Path() != pkg.Path() {
		return FunctionNode{}, false
	}
	key := fn.Name()
	if sig, ok := fn.Type().(*types.Signature); ok && sig.Recv() != nil {
		key = receiverTypeName(sig.Recv().Type()) + "." + fn.Name()
	}
	node, ok := nodesByKey[key]
	return node, ok
}

func functionKey(fn *ast.FuncDecl) string {
	if fn.Recv == nil || len(fn.Recv.List) == 0 {
		return fn.Name.Name
	}
	return receiverExprString(fn.Recv.List[0].Type) + "." + fn.Name.Name
}

func functionLabel(fn *ast.FuncDecl) string {
	if fn.Recv == nil || len(fn.Recv.List) == 0 {
		return fn.Name.Name
	}
	return receiverExprString(fn.Recv.List[0].Type) + "." + fn.Name.Name
}

func receiverExprString(expr ast.Expr) string {
	var buffer bytes.Buffer
	_ = printer.Fprint(&buffer, token.NewFileSet(), expr)
	return buffer.String()
}

func receiverTypeName(typ types.Type) string {
	switch value := typ.(type) {
	case *types.Pointer:
		return "*" + receiverTypeName(value.Elem())
	case *types.Named:
		return value.Obj().Name()
	default:
		return types.TypeString(typ, func(pkg *types.Package) string {
			if pkg == nil {
				return ""
			}
			return pkg.Name()
		})
	}
}

func moduleForFile(file string) string {
	switch file {
	case "board.go", "types.go", "errors.go":
		return "engine"
	case "model.go", "trainer.go":
		return "model"
	case "mcts.go":
		return "search"
	case "selfplay.go", "replay.go", "match.go", "autotrain.go":
		return "learning"
	case "main.go", "cli_common.go", "progress.go", "play_cmd.go", "selfplay_cmd.go", "train_cmd.go", "eval_cmd.go", "predict_cmd.go", "autotrain_cmd.go", "practical.go":
		return "cli"
	default:
		if strings.HasSuffix(file, "_test.go") {
			return "tests"
		}
		return "other"
	}
}

func renderDOT(graph CallGraph) string {
	modules := sortedModuleNames(graph.NodesByModule)
	var buffer strings.Builder
	buffer.WriteString("digraph connect4 {\n")
	buffer.WriteString("  rankdir=LR;\n")
	buffer.WriteString("  graph [fontname=\"Helvetica\", compound=true];\n")
	buffer.WriteString("  node [shape=box, style=rounded, fontname=\"Helvetica\", fontsize=10];\n")
	buffer.WriteString("  edge [fontname=\"Helvetica\", fontsize=9, color=\"#64748b\"];\n")

	for index, module := range modules {
		clusterName := fmt.Sprintf("cluster_%d", index)
		buffer.WriteString(fmt.Sprintf("  subgraph %s {\n", clusterName))
		buffer.WriteString(fmt.Sprintf("    label=%q;\n", module))
		buffer.WriteString("    color=\"#c7d2fe\";\n")
		for _, node := range graph.NodesByModule[module] {
			buffer.WriteString(fmt.Sprintf("    %q [label=%q];\n", node.Key, node.Label))
		}
		buffer.WriteString("  }\n")
	}

	sources := sortedNodeKeys(graph.Edges)
	for _, source := range sources {
		var targets []string
		for target := range graph.Edges[source] {
			targets = append(targets, target)
		}
		sort.Strings(targets)
		for _, target := range targets {
			buffer.WriteString(fmt.Sprintf("  %q -> %q;\n", source, target))
		}
	}
	buffer.WriteString("}\n")
	return buffer.String()
}

func renderHTML(graph CallGraph, svgName string) string {
	data := interactiveData(graph)
	jsonData, _ := json.Marshal(data)

	page := template.Must(template.New("callgraph").Parse(`<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Connect4 Callgraph</title>
  <style>
    :root {
      --bg: #f8fafc;
      --panel: #ffffff;
      --border: #cbd5e1;
      --muted: #475569;
      --text: #0f172a;
      --accent: #2563eb;
      --accent-soft: #dbeafe;
      --edge: #94a3b8;
      --engine: #dcfce7;
      --model: #ede9fe;
      --search: #fef3c7;
      --learning: #fee2e2;
      --cli: #dbeafe;
      --tests: #e2e8f0;
      --other: #f1f5f9;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, sans-serif; background: var(--bg); color: var(--text); }
    header { padding: 1rem 1.5rem; border-bottom: 1px solid var(--border); background: var(--panel); }
    header h1 { margin: 0 0 0.35rem; font-size: 1.8rem; }
    header p { margin: 0.2rem 0; color: var(--muted); max-width: 70rem; }
    .app { display: grid; grid-template-columns: 320px 1fr; min-height: calc(100vh - 110px); }
    aside { border-right: 1px solid var(--border); background: var(--panel); padding: 1rem; overflow: auto; }
    main { padding: 1rem; overflow: auto; }
    h2, h3 { margin: 0 0 0.6rem; }
    .controls { display: grid; gap: 0.75rem; margin-bottom: 1rem; }
    .controls label { display: grid; gap: 0.25rem; font-size: 0.9rem; color: var(--muted); }
    input, select, button { font: inherit; }
    input, select { padding: 0.55rem 0.65rem; border: 1px solid var(--border); border-radius: 8px; background: white; }
    button { padding: 0.6rem 0.8rem; border-radius: 8px; border: 1px solid var(--border); background: white; cursor: pointer; }
    button:hover { border-color: var(--accent); color: var(--accent); }
    .summary { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0.75rem; margin-bottom: 1rem; }
    .stat, .panel { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 0.9rem 1rem; }
    .stat strong { display: block; font-size: 1.3rem; }
    .module-list, .function-list, .edge-list { display: grid; gap: 0.45rem; }
    .module-item, .function-item { padding: 0.7rem 0.8rem; border-radius: 10px; border: 1px solid var(--border); background: white; cursor: pointer; }
    .module-item.active, .function-item.active { border-color: var(--accent); background: var(--accent-soft); }
    .module-name { font-weight: 700; }
    .meta { color: var(--muted); font-size: 0.85rem; }
    .pill-row { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 0.45rem; }
    .pill { display: inline-flex; align-items: center; gap: 0.35rem; font-size: 0.8rem; padding: 0.18rem 0.5rem; border-radius: 999px; border: 1px solid var(--border); background: white; }
    .module-engine { background: var(--engine); }
    .module-model { background: var(--model); }
    .module-search { background: var(--search); }
    .module-learning { background: var(--learning); }
    .module-cli { background: var(--cli); }
    .module-tests { background: var(--tests); }
    .module-other { background: var(--other); }
    .overview { display: grid; gap: 1rem; }
    .module-graph { width: 100%; height: 420px; border: 1px solid var(--border); border-radius: 12px; background: white; }
    .focus-layout { display: grid; grid-template-columns: minmax(240px, 1fr) minmax(280px, 1.2fr) minmax(240px, 1fr); gap: 1rem; }
    .focus-svg { width: 100%; height: 520px; border: 1px solid var(--border); border-radius: 12px; background: white; }
    .small { font-size: 0.85rem; color: var(--muted); }
    .link-row { margin-top: 0.5rem; }
    .link-row a { color: var(--accent); text-decoration: none; }
    .link-row a:hover { text-decoration: underline; }
    .empty { color: var(--muted); font-style: italic; }
  </style>
</head>
<body>
  <header>
    <h1>Connect4 Callgraph</h1>
    <p>This view groups functions by logical module instead of source file. Start with the module map, then select a module or search for a function to inspect callers and callees without drawing every edge at once.</p>
    <p class="small">Raw export still exists if you need it: <a href="{{.SVG}}" target="_blank" rel="noreferrer">{{.SVG}}</a></p>
  </header>
  <div class="app">
    <aside>
      <div class="controls">
        <label>
          Search functions
          <input id="search" type="search" placeholder="runAutoTrainCommand, searchPosition, ..." />
        </label>
        <label>
          Focus module
          <select id="moduleSelect"></select>
        </label>
        <button id="resetButton" type="button">Reset focus</button>
      </div>
      <div class="panel">
        <h2>Modules</h2>
        <div id="moduleList" class="module-list"></div>
      </div>
      <div class="panel" style="margin-top: 1rem;">
        <h2>Functions</h2>
        <div id="functionList" class="function-list"></div>
      </div>
    </aside>
    <main>
      <div class="summary">
        <div class="stat"><div class="meta">Modules</div><strong id="moduleCount"></strong></div>
        <div class="stat"><div class="meta">Functions</div><strong id="functionCount"></strong></div>
        <div class="stat"><div class="meta">Edges</div><strong id="edgeCount"></strong></div>
      </div>
      <div class="overview">
        <div class="panel">
          <h2>Module map</h2>
          <p class="small">Module-to-module edges are aggregated. Click a module to focus the explorer below.</p>
          <svg id="moduleGraph" class="module-graph" viewBox="0 0 1100 420"></svg>
        </div>
        <div class="panel">
          <h2 id="focusTitle">Function focus</h2>
          <p id="focusSubtitle" class="small">Pick a function to see callers on the left and callees on the right.</p>
          <div class="focus-layout">
            <div>
              <h3>Callers</h3>
              <div id="callerList" class="edge-list"></div>
            </div>
            <div>
              <svg id="focusGraph" class="focus-svg" viewBox="0 0 920 520"></svg>
            </div>
            <div>
              <h3>Callees</h3>
              <div id="calleeList" class="edge-list"></div>
            </div>
          </div>
        </div>
      </div>
    </main>
  </div>
  <script>
    const DATA = {{.Data}};
    const moduleOrder = ["cli", "learning", "search", "model", "engine", "tests", "other"];
    const state = {
      module: "",
      functionKey: "",
      search: ""
    };

    const nodesByKey = new Map(DATA.nodes.map(node => [node.key, node]));
    const outgoing = new Map();
    const incoming = new Map();
    for (const edge of DATA.edges) {
      if (!outgoing.has(edge.source)) outgoing.set(edge.source, []);
      if (!incoming.has(edge.target)) incoming.set(edge.target, []);
      outgoing.get(edge.source).push(edge.target);
      incoming.get(edge.target).push(edge.source);
    }

    const searchInput = document.getElementById("search");
    const moduleSelect = document.getElementById("moduleSelect");
    const resetButton = document.getElementById("resetButton");
    const moduleList = document.getElementById("moduleList");
    const functionList = document.getElementById("functionList");
    const callerList = document.getElementById("callerList");
    const calleeList = document.getElementById("calleeList");
    const focusTitle = document.getElementById("focusTitle");
    const focusSubtitle = document.getElementById("focusSubtitle");

    document.getElementById("moduleCount").textContent = String(DATA.modules.length);
    document.getElementById("functionCount").textContent = String(DATA.nodes.length);
    document.getElementById("edgeCount").textContent = String(DATA.edges.length);

    searchInput.addEventListener("input", () => {
      state.search = searchInput.value.trim().toLowerCase();
      if (state.functionKey && !matchesSearch(nodesByKey.get(state.functionKey))) {
        state.functionKey = "";
      }
      render();
    });

    moduleSelect.addEventListener("change", () => {
      state.module = moduleSelect.value;
      if (state.functionKey) {
        const node = nodesByKey.get(state.functionKey);
        if (node && state.module && node.module !== state.module) {
          state.functionKey = "";
        }
      }
      render();
    });

    resetButton.addEventListener("click", () => {
      state.module = "";
      state.functionKey = "";
      state.search = "";
      searchInput.value = "";
      render();
    });

    function matchesSearch(node) {
      if (!node) return false;
      if (!state.search) return true;
      const haystack = (node.label + " " + node.module + " " + node.file).toLowerCase();
      return haystack.includes(state.search);
    }

    function sortedModules() {
      const order = new Map(moduleOrder.map((name, index) => [name, index]));
      return [...DATA.modules].sort((a, b) => {
        const left = order.has(a.name) ? order.get(a.name) : 999;
        const right = order.has(b.name) ? order.get(b.name) : 999;
        if (left !== right) return left - right;
        return a.name.localeCompare(b.name);
      });
    }

    function filteredNodes() {
      return DATA.nodes
        .filter(node => !state.module || node.module === state.module)
        .filter(matchesSearch)
        .sort((a, b) => a.label.localeCompare(b.label));
    }

    function renderModuleSelect() {
      moduleSelect.innerHTML = "";
      const all = document.createElement("option");
      all.value = "";
      all.textContent = "All modules";
      moduleSelect.appendChild(all);
      for (const module of sortedModules()) {
        const option = document.createElement("option");
        option.value = module.name;
        option.textContent = module.name + " (" + module.function_count + ")";
        if (module.name === state.module) option.selected = true;
        moduleSelect.appendChild(option);
      }
    }

    function renderModuleList() {
      moduleList.innerHTML = "";
      for (const module of sortedModules()) {
        const item = document.createElement("button");
        item.type = "button";
        item.className = "module-item module-" + module.name + (module.name === state.module ? " active" : "");
        item.innerHTML =
          '<div class="module-name">' + module.name + '</div>' +
          '<div class="meta">' + module.function_count + ' functions</div>';
        item.addEventListener("click", () => {
          state.module = state.module === module.name ? "" : module.name;
          if (state.functionKey) {
            const node = nodesByKey.get(state.functionKey);
            if (node && state.module && node.module !== state.module) {
              state.functionKey = "";
            }
          }
          render();
        });
        moduleList.appendChild(item);
      }
    }

    function renderFunctionList() {
      functionList.innerHTML = "";
      const nodes = filteredNodes();
      if (nodes.length === 0) {
        functionList.innerHTML = '<div class="empty">No functions match the current filter.</div>';
        return;
      }
      for (const node of nodes) {
        const callers = (incoming.get(node.key) || []).length;
        const callees = (outgoing.get(node.key) || []).length;
        const item = document.createElement("button");
        item.type = "button";
        item.className = "function-item" + (node.key === state.functionKey ? " active" : "");
        item.innerHTML =
          '<div class="module-name">' + node.label + '</div>' +
          '<div class="meta">' + node.module + ' • ' + node.file + '</div>' +
          '<div class="pill-row">' +
            '<span class="pill">callers ' + callers + '</span>' +
            '<span class="pill">callees ' + callees + '</span>' +
          '</div>';
        item.addEventListener("click", () => {
          state.functionKey = state.functionKey === node.key ? "" : node.key;
          renderFocus();
          renderFunctionList();
        });
        functionList.appendChild(item);
      }
    }

    function renderModuleGraph() {
      const svg = document.getElementById("moduleGraph");
      svg.innerHTML = "";
      const modules = sortedModules().filter(module => !state.search || module.name.includes(state.search));
      const positions = new Map();
      const width = 1040;
      const xStep = width / Math.max(modules.length, 1);
      modules.forEach((module, index) => {
        positions.set(module.name, { x: 100 + index * xStep, y: 170, width: 150, height: 64 });
      });

      const defs = document.createElementNS("http://www.w3.org/2000/svg", "defs");
      const marker = document.createElementNS("http://www.w3.org/2000/svg", "marker");
      marker.setAttribute("id", "arrow");
      marker.setAttribute("markerWidth", "10");
      marker.setAttribute("markerHeight", "10");
      marker.setAttribute("refX", "9");
      marker.setAttribute("refY", "3");
      marker.setAttribute("orient", "auto");
      const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
      path.setAttribute("d", "M0,0 L0,6 L9,3 z");
      path.setAttribute("fill", "#94a3b8");
      marker.appendChild(path);
      defs.appendChild(marker);
      svg.appendChild(defs);

      for (const edge of DATA.module_edges) {
        if (!positions.has(edge.source) || !positions.has(edge.target) || edge.source === edge.target) continue;
        if (state.module && edge.source !== state.module && edge.target !== state.module) continue;
        const left = positions.get(edge.source);
        const right = positions.get(edge.target);
        const line = document.createElementNS("http://www.w3.org/2000/svg", "path");
        const startX = left.x + left.width;
        const startY = left.y + left.height / 2;
        const endX = right.x;
        const endY = right.y + right.height / 2;
        const midX = (startX + endX) / 2;
        line.setAttribute("d", "M " + startX + " " + startY + " C " + midX + " " + startY + ", " + midX + " " + endY + ", " + endX + " " + endY);
        line.setAttribute("fill", "none");
        line.setAttribute("stroke", state.module && (edge.source === state.module || edge.target === state.module) ? "#2563eb" : "#94a3b8");
        line.setAttribute("stroke-width", String(Math.max(1.5, Math.min(8, edge.count))));
        line.setAttribute("marker-end", "url(#arrow)");
        svg.appendChild(line);

        const label = document.createElementNS("http://www.w3.org/2000/svg", "text");
        label.setAttribute("x", String(midX));
        label.setAttribute("y", String((startY + endY) / 2 - 8));
        label.setAttribute("text-anchor", "middle");
        label.setAttribute("font-size", "12");
        label.setAttribute("fill", "#334155");
        label.textContent = String(edge.count);
        svg.appendChild(label);
      }

      for (const module of modules) {
        const pos = positions.get(module.name);
        const group = document.createElementNS("http://www.w3.org/2000/svg", "g");
        group.style.cursor = "pointer";
        group.addEventListener("click", () => {
          state.module = state.module === module.name ? "" : module.name;
          if (state.functionKey) {
            const node = nodesByKey.get(state.functionKey);
            if (node && state.module && node.module !== state.module) state.functionKey = "";
          }
          render();
        });

        const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
        rect.setAttribute("x", String(pos.x));
        rect.setAttribute("y", String(pos.y));
        rect.setAttribute("width", String(pos.width));
        rect.setAttribute("height", String(pos.height));
        rect.setAttribute("rx", "14");
        rect.setAttribute("fill", state.module === module.name ? "#bfdbfe" : "white");
        rect.setAttribute("stroke", state.module === module.name ? "#2563eb" : "#94a3b8");
        rect.setAttribute("stroke-width", state.module === module.name ? "2.4" : "1.2");
        group.appendChild(rect);

        const name = document.createElementNS("http://www.w3.org/2000/svg", "text");
        name.setAttribute("x", String(pos.x + pos.width / 2));
        name.setAttribute("y", String(pos.y + 26));
        name.setAttribute("text-anchor", "middle");
        name.setAttribute("font-size", "15");
        name.setAttribute("font-weight", "700");
        name.textContent = module.name;
        group.appendChild(name);

        const count = document.createElementNS("http://www.w3.org/2000/svg", "text");
        count.setAttribute("x", String(pos.x + pos.width / 2));
        count.setAttribute("y", String(pos.y + 46));
        count.setAttribute("text-anchor", "middle");
        count.setAttribute("font-size", "12");
        count.setAttribute("fill", "#475569");
        count.textContent = module.function_count + " functions";
        group.appendChild(count);

        svg.appendChild(group);
      }
    }

    function renderFocus() {
      const svg = document.getElementById("focusGraph");
      svg.innerHTML = "";
      callerList.innerHTML = "";
      calleeList.innerHTML = "";

      if (!state.functionKey) {
        focusTitle.textContent = state.module ? "Function focus: " + state.module : "Function focus";
        focusSubtitle.textContent = "Pick a function to see callers on the left and callees on the right.";
        callerList.innerHTML = '<div class="empty">Select a function first.</div>';
        calleeList.innerHTML = '<div class="empty">Select a function first.</div>';
        return;
      }

      const center = nodesByKey.get(state.functionKey);
      const callers = (incoming.get(center.key) || []).map(key => nodesByKey.get(key)).sort((a, b) => a.label.localeCompare(b.label));
      const callees = (outgoing.get(center.key) || []).map(key => nodesByKey.get(key)).sort((a, b) => a.label.localeCompare(b.label));

      focusTitle.textContent = center.label;
      focusSubtitle.textContent = center.module + " module • " + center.file;

      renderEdgeList(callerList, callers);
      renderEdgeList(calleeList, callees);

      const width = 920;
      const columnX = { left: 120, center: width / 2, right: width - 120 };
      const leftNodes = callers.slice(0, 12);
      const rightNodes = callees.slice(0, 12);
      const leftY = laneYPositions(leftNodes.length, 520);
      const rightY = laneYPositions(rightNodes.length, 520);

      for (let index = 0; index < leftNodes.length; index++) {
        drawNode(svg, leftNodes[index], columnX.left, leftY[index], false);
        drawEdge(svg, columnX.left + 110, leftY[index], columnX.center - 110, 260, "#94a3b8");
      }
      for (let index = 0; index < rightNodes.length; index++) {
        drawNode(svg, rightNodes[index], columnX.right, rightY[index], false);
        drawEdge(svg, columnX.center + 110, 260, columnX.right - 110, rightY[index], "#94a3b8");
      }
      drawNode(svg, center, columnX.center, 260, true);
    }

    function renderEdgeList(container, nodes) {
      if (nodes.length === 0) {
        container.innerHTML = '<div class="empty">None</div>';
        return;
      }
      for (const node of nodes) {
        const item = document.createElement("button");
        item.type = "button";
        item.className = "function-item";
        item.innerHTML =
          '<div class="module-name">' + node.label + '</div>' +
          '<div class="meta">' + node.module + ' • ' + node.file + '</div>';
        item.addEventListener("click", () => {
          state.module = node.module;
          state.functionKey = node.key;
          render();
        });
        container.appendChild(item);
      }
    }

    function drawNode(svg, node, cx, cy, selected) {
      const group = document.createElementNS("http://www.w3.org/2000/svg", "g");
      group.style.cursor = "pointer";
      group.addEventListener("click", () => {
        state.module = node.module;
        state.functionKey = node.key;
        render();
      });
      const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      rect.setAttribute("x", String(cx - 110));
      rect.setAttribute("y", String(cy - 28));
      rect.setAttribute("width", "220");
      rect.setAttribute("height", "56");
      rect.setAttribute("rx", "12");
      rect.setAttribute("fill", selected ? "#dbeafe" : "white");
      rect.setAttribute("stroke", selected ? "#2563eb" : "#94a3b8");
      rect.setAttribute("stroke-width", selected ? "2.4" : "1.2");
      group.appendChild(rect);

      const title = document.createElementNS("http://www.w3.org/2000/svg", "text");
      title.setAttribute("x", String(cx));
      title.setAttribute("y", String(cy - 4));
      title.setAttribute("text-anchor", "middle");
      title.setAttribute("font-size", "13");
      title.setAttribute("font-weight", "700");
      title.textContent = node.label;
      group.appendChild(title);

      const subtitle = document.createElementNS("http://www.w3.org/2000/svg", "text");
      subtitle.setAttribute("x", String(cx));
      subtitle.setAttribute("y", String(cy + 14));
      subtitle.setAttribute("text-anchor", "middle");
      subtitle.setAttribute("font-size", "11");
      subtitle.setAttribute("fill", "#475569");
      subtitle.textContent = node.module + " • " + node.file;
      group.appendChild(subtitle);
      svg.appendChild(group);
    }

    function drawEdge(svg, x1, y1, x2, y2, color) {
      const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
      const midX = (x1 + x2) / 2;
      path.setAttribute("d", "M " + x1 + " " + y1 + " C " + midX + " " + y1 + ", " + midX + " " + y2 + ", " + x2 + " " + y2);
      path.setAttribute("fill", "none");
      path.setAttribute("stroke", color);
      path.setAttribute("stroke-width", "1.5");
      svg.appendChild(path);
    }

    function laneYPositions(count, height) {
      if (count === 0) return [];
      if (count === 1) return [height / 2];
      const top = 44;
      const bottom = height - 44;
      const step = (bottom - top) / (count - 1);
      return Array.from({ length: count }, (_, index) => top + index * step);
    }

    function render() {
      renderModuleSelect();
      renderModuleList();
      renderFunctionList();
      renderModuleGraph();
      renderFocus();
    }

    render();
  </script>
</body>
</html>`))

	var buffer bytes.Buffer
	_ = page.Execute(&buffer, struct {
		Data template.JS
		SVG  string
	}{
		Data: template.JS(jsonData),
		SVG:  svgName,
	})
	return buffer.String()
}

func interactiveData(graph CallGraph) InteractiveData {
	modules := sortedModuleNames(graph.NodesByModule)
	moduleSummaries := make([]ModuleSummary, 0, len(modules))
	for _, module := range modules {
		moduleSummaries = append(moduleSummaries, ModuleSummary{
			Name:          module,
			FunctionCount: len(graph.NodesByModule[module]),
		})
	}

	nodes := make([]FunctionNode, 0, len(graph.NodesByKey))
	for _, node := range graph.NodesByKey {
		nodes = append(nodes, node)
	}
	sort.Slice(nodes, func(i, j int) bool {
		if nodes[i].Module == nodes[j].Module {
			return nodes[i].Label < nodes[j].Label
		}
		return nodes[i].Module < nodes[j].Module
	})

	edges := make([]GraphEdge, 0)
	moduleEdgeCounts := map[string]int{}
	for _, source := range sortedNodeKeys(graph.Edges) {
		var targets []string
		for target := range graph.Edges[source] {
			targets = append(targets, target)
		}
		sort.Strings(targets)
		sourceNode := graph.NodesByKey[source]
		for _, target := range targets {
			targetNode := graph.NodesByKey[target]
			edges = append(edges, GraphEdge{
				Source:       source,
				Target:       target,
				SourceModule: sourceNode.Module,
				TargetModule: targetNode.Module,
			})
			key := sourceNode.Module + "->" + targetNode.Module
			moduleEdgeCounts[key]++
		}
	}

	moduleEdges := make([]ModuleEdge, 0, len(moduleEdgeCounts))
	for key, count := range moduleEdgeCounts {
		parts := strings.SplitN(key, "->", 2)
		moduleEdges = append(moduleEdges, ModuleEdge{
			Source: parts[0],
			Target: parts[1],
			Count:  count,
		})
	}
	sort.Slice(moduleEdges, func(i, j int) bool {
		if moduleEdges[i].Source == moduleEdges[j].Source {
			return moduleEdges[i].Target < moduleEdges[j].Target
		}
		return moduleEdges[i].Source < moduleEdges[j].Source
	})

	return InteractiveData{
		Modules:     moduleSummaries,
		Nodes:       nodes,
		Edges:       edges,
		ModuleEdges: moduleEdges,
	}
}

func sortedNodeKeys(edges map[string]map[string]bool) []string {
	keys := make([]string, 0, len(edges))
	for key := range edges {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	return keys
}

func sortedModuleNames(nodesByModule map[string][]FunctionNode) []string {
	names := make([]string, 0, len(nodesByModule))
	for module := range nodesByModule {
		names = append(names, module)
	}
	sort.Strings(names)
	return names
}
