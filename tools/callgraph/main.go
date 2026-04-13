package main

import (
	"bytes"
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
	Key   string
	Label string
	File  string
}

// CallGraph contains the collected local functions and edges between them.
type CallGraph struct {
	NodesByFile map[string][]FunctionNode
	Edges       map[string]map[string]bool
}

func main() {
	dir := flag.String("dir", ".", "directory containing the Go package to analyze")
	out := flag.String("out", "", "path to write the DOT callgraph")
	htmlOut := flag.String("html", "", "path to write an HTML wrapper for the SVG output")
	svgName := flag.String("svg-name", "callgraph.svg", "SVG filename referenced by the HTML wrapper")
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
		if err := os.WriteFile(*htmlOut, []byte(renderHTML(*svgName)), 0o600); err != nil {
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
	for _, file := range pkgAST.Files {
		files = append(files, file)
		for _, decl := range file.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if !ok || fn.Name == nil {
				continue
			}
			key := functionKey(fn)
			node := FunctionNode{
				Key:   key,
				Label: functionLabel(fn),
				File:  filepath.Base(fset.Position(fn.Pos()).Filename),
			}
			nodesByPos[fn.Name.Pos()] = node
			nodesByKey[key] = node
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
		NodesByFile: map[string][]FunctionNode{},
		Edges:       map[string]map[string]bool{},
	}
	for _, node := range nodesByKey {
		graph.NodesByFile[node.File] = append(graph.NodesByFile[node.File], node)
	}
	for file := range graph.NodesByFile {
		sort.Slice(graph.NodesByFile[file], func(i, j int) bool {
			return graph.NodesByFile[file][i].Label < graph.NodesByFile[file][j].Label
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

func renderDOT(graph CallGraph) string {
	var files []string
	for file := range graph.NodesByFile {
		files = append(files, file)
	}
	sort.Strings(files)

	var buffer strings.Builder
	buffer.WriteString("digraph connect4 {\n")
	buffer.WriteString("  rankdir=LR;\n")
	buffer.WriteString("  graph [fontname=\"Helvetica\"];\n")
	buffer.WriteString("  node [shape=box, style=rounded, fontname=\"Helvetica\", fontsize=10];\n")
	buffer.WriteString("  edge [fontname=\"Helvetica\", fontsize=9];\n")

	for index, file := range files {
		clusterName := fmt.Sprintf("cluster_%d", index)
		buffer.WriteString(fmt.Sprintf("  subgraph %s {\n", clusterName))
		buffer.WriteString(fmt.Sprintf("    label=%q;\n", file))
		buffer.WriteString("    color=\"#c7d2fe\";\n")
		for _, node := range graph.NodesByFile[file] {
			buffer.WriteString(fmt.Sprintf("    %q [label=%q];\n", node.Key, node.Label))
		}
		buffer.WriteString("  }\n")
	}

	var sources []string
	for source := range graph.Edges {
		sources = append(sources, source)
	}
	sort.Strings(sources)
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

func renderHTML(svgName string) string {
	page := template.Must(template.New("callgraph").Parse(`<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Connect4 Callgraph</title>
  <style>
    body { font-family: system-ui, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }
    header { padding: 1rem 1.5rem; border-bottom: 1px solid #cbd5e1; background: white; }
    main { padding: 1rem; }
    object { width: 100%; height: 92vh; border: 1px solid #cbd5e1; background: white; }
    code { background: #e2e8f0; padding: 0.1rem 0.3rem; border-radius: 4px; }
  </style>
</head>
<body>
  <header>
    <h1>Connect4 Callgraph</h1>
    <p>Static local-function callgraph generated from the Go source. Open the SVG directly or zoom in with your browser.</p>
  </header>
  <main>
    <object data="{{.SVG}}" type="image/svg+xml"></object>
  </main>
</body>
</html>`))

	var buffer bytes.Buffer
	_ = page.Execute(&buffer, struct{ SVG string }{SVG: svgName})
	return buffer.String()
}
