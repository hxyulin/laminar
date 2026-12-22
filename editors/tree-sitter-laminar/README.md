# Tree-sitter Grammar & Editor Support for Laminar (`.lam`)

Provides syntax highlighting (with distinct faces for `comptime` / `export` / `ident` metaprogramming and `{expr}` interpolations) plus embedded CUDA / Metal / GLSL highlighting inside `intrinsic` and `prelude` blocks.

## Build Parser (Requires `tree-sitter-cli`)

```sh
cd editors/tree-sitter-laminar
tree-sitter generate
tree-sitter parse ../../stdlib/core/moe.lam
```

## Neovim (`nvim-treesitter` + `nvim-lspconfig`)

```lua
-- Register .lam filetype
vim.filetype.add({ extension = { lam = "laminar" } })

-- Start built-in `laminar lsp`
vim.api.nvim_create_autocmd("FileType", {
  pattern = "laminar",
  callback = function(ev)
    vim.lsp.start({
      name = "laminar-lsp",
      cmd = { "laminar", "lsp" },
      root_dir = vim.fs.root(ev.buf, { "Cargo.toml", ".git" }),
    })
  end,
})
```

## Helix (`languages.toml`)

```toml
[[language]]
name = "laminar"
scope = "source.laminar"
file-types = ["lam"]
comment-token = "//"
language-servers = ["laminar-lsp"]
auto-format = true

[language-server.laminar-lsp]
command = "laminar"
args = ["lsp"]
```
