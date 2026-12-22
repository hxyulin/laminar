; Comments
(line_comment) @comment
(block_comment) @comment

; Compile-time metaprogramming — highlighted distinctly from runtime code!
[
  "comptime"
  "export"
  "ident"
] @keyword.directive

(string_interpolation) @embedded

; Core language keywords
[
  "kernel"
  "graph"
  "rewrite"
  "prelude"
  "type"
  "mod"
  "import"
  "uses"
  "map"
  "reduce_rows"
  "once"
  "schedule"
  "tune"
  "epilogue"
  "intrinsic"
  "let"
  "mut"
  "return"
  "if"
  "else"
  "for"
  "in"
  "as"
] @keyword

; Buffer roles & scalar parameter keyword
(arg_role) @storageclass

; Types & dtypes
(dtype) @type.builtin
(generic_kind) @type.builtin
(backend_name) @constant.builtin
"Tensor" @type.builtin

; Attributes
(attribute name: (identifier) @attribute)

; Declarations & calls
(kernel_item name: (identifier) @function)
(graph_item name: (identifier) @function)
(rewrite_item name: (identifier) @function)
(export_item template: (identifier) @function)
(export_item alias: (identifier) @function)
(type_alias_item name: (identifier) @type)
(generic_param name: (identifier) @type.parameter)
(descriptor_call kind: _ @function.macro)
(call_expression function: (identifier) @function.call)

; Literals
(boolean_literal) @boolean
(number_literal) @number
(string_literal) @string
(raw_string_literal) @string.special
(string_escape) @string.escape

; Punctuation & operators
[
  "+" "-" "*" "/" "%"
  "==" "!=" "<" "<=" ">" ">="
  "&&" "||" "!" "&" "|" "^" "<<" ">>"
  "=" "->" ".." "..="
] @operator

["(" ")" "[" "]" "{" "}"] @punctuation.bracket
["," ":" ";" "#"] @punctuation.delimiter
