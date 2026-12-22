# Laminar VS Code / Cursor Extension

Install locally for instant `.lam` syntax highlighting (with distinct highlighting for `comptime` / `export` / `ident` and `{expr}` interpolations):

```sh
ln -s "$(pwd)/editors/vscode-laminar" ~/.vscode/extensions/laminar-lang
```

Pair with any generic LSP bridge (or VS Code LSP client) pointing at `laminar lsp` for live diagnostics, workspace symbol search across comptime-generated kernels, hover expansion previews, go-to-definition, semantic tokens, and format-on-save.
