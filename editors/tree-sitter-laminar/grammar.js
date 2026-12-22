/// Tree-sitter grammar for Laminar's `.lam` kernel & graph DSL.
/// Supports `ScalarKernel` (`map` / `reduce_rows`), hardware descriptors (`moe_desc`,
/// `tiled_gemm`, `attention_desc`, `utility_desc`, `scan`, `dflash_desc`, `contract`),
/// typed SSA `graph` / `rewrite`, raw-string `prelude` / `intrinsic` blocks (with
/// backend language injections), and Phase 1 generics + `comptime` metaprogramming.

module.exports = grammar({
  name: "laminar",

  extras: ($) => [/\s/, $.line_comment, $.block_comment],

  word: ($) => $.identifier,

  conflicts: ($) => [
    [$.comptime_if_expr, $.comptime_if_stmt],
    [$.binary_expression, $.generic_arg_list],
  ],

  rules: {
    source_file: ($) => repeat($._top_item),

    _top_item: ($) =>
      choice(
        $.mod_item,
        $.import_item,
        $.prelude_item,
        $.type_alias_item,
        $.kernel_item,
        $.export_item,
        $.for_comptime_item,
        $.comptime_if_top_item,
        $.graph_item,
        $.rewrite_item
      ),

    attribute: ($) =>
      seq("#", "[", field("name", $.identifier), optional($.arg_tuple), "]"),

    mod_item: ($) => seq("mod", field("name", $.identifier), ";"),

    import_item: ($) => seq("import", field("path", $.string_literal), ";"),

    prelude_item: ($) =>
      seq(
        "prelude",
        field("backend", $.backend_name),
        field("name", $.identifier),
        "{",
        field("code", $.raw_string_literal),
        ";",
        "}"
      ),

    backend_name: (_) => choice("cuda", "metal", "vulkan", "cpu", "level_zero"),

    type_alias_item: ($) =>
      seq(
        "type",
        field("name", $.identifier),
        optional($.generic_param_list),
        "=",
        optional($.arg_role),
        $.type_expr,
        ";"
      ),

    kernel_item: ($) =>
      seq(
        repeat($.attribute),
        "kernel",
        field("name", $.identifier),
        optional($.generic_param_list),
        optional($.kernel_param_list),
        field("body", $.kernel_body)
      ),

    generic_param_list: ($) =>
      seq("<", commaSep($.generic_param), optional(","), ">"),

    generic_param: ($) =>
      seq(
        optional("comptime"),
        field("name", $.identifier),
        optional(seq(":", field("kind", $.generic_kind))),
        optional(seq("=", field("default", $.expression)))
      ),

    generic_kind: (_) => choice("dtype", "dim", "u32", "i64", "bool", "str", "ident"),

    kernel_param_list: ($) =>
      seq(
        "(",
        repeat(choice($.kernel_param, $.comptime_if_param, ",")),
        ")"
      ),

    comptime_if_param: ($) =>
      seq(
        "comptime",
        "if",
        field("condition", $.expression),
        "{",
        repeat(choice($.kernel_param, ",")),
        "}",
        optional(
          seq(
            "else",
            "{",
            repeat(choice($.kernel_param, ",")),
            "}"
          )
        )
      ),

    kernel_param: ($) =>
      seq(
        field("role", $.arg_role),
        field("name", $.identifier),
        ":",
        field("type", $.type_expr),
        optional(",")
      ),

    arg_role: (_) =>
      choice("act", "weight", "out", "state", "meta", "scratch", "param"),

    kernel_body: ($) => seq("{", repeat($._kernel_member), "}"),

    _kernel_member: ($) =>
      choice(
        $.map_block,
        $.reduce_rows_block,
        $.descriptor_call,
        $.schedule_block,
        $.tune_block,
        $.epilogue_block,
        $.intrinsic_block,
        $.uses_stmt,
        $.comptime_if_stmt,
        $.comptime_for_stmt,
        $.statement
      ),

    uses_stmt: ($) => seq("uses", field("prelude", $.identifier), ";"),

    map_block: ($) =>
      seq(
        "map",
        field("var", $.identifier),
        "in",
        field("range", $.range_expression),
        $.block
      ),

    reduce_rows_block: ($) =>
      seq(
        "reduce_rows",
        commaSep1($.range_binding),
        $.block
      ),

    range_binding: ($) =>
      seq(field("var", $.identifier), "in", field("range", $.range_expression)),

    descriptor_call: ($) =>
      seq(
        field(
          "kind",
          choice(
            "moe_desc",
            "utility_desc",
            "tiled_gemm",
            "attention_desc",
            "dflash_desc",
            "scan",
            "contract"
          )
        ),
        optional(field("name", $.identifier)),
        "(",
        repeat(choice($.kv_field, $.comptime_if_field, ",")),
        ")",
        optional(";")
      ),

    kv_field: ($) =>
      seq(field("key", $.identifier), choice("=", ":"), field("value", $.expression), optional(",")),

    comptime_if_field: ($) =>
      seq(
        "comptime",
        "if",
        field("condition", $.expression),
        "{",
        repeat(choice($.kv_field, ",")),
        "}",
        optional(seq("else", "{", repeat(choice($.kv_field, ",")), "}"))
      ),

    schedule_block: ($) =>
      seq("schedule", "{", repeat(choice($.kv_field, ",")), "}"),

    tune_block: ($) =>
      seq("tune", "{", repeat(choice($.kv_field, $.statement, ",")), "}"),

    epilogue_block: ($) =>
      seq("epilogue", "{", repeat(choice($.statement, $.expression, ",")), "}"),

    intrinsic_block: ($) =>
      seq(
        "intrinsic",
        field("backend", $.backend_name),
        "{",
        field("code", $.raw_string_literal),
        optional(";"),
        "}"
      ),

    export_item: ($) =>
      seq(
        repeat($.attribute),
        "export",
        field("template", $.identifier),
        optional($.generic_arg_list),
        optional(seq("as", field("alias", choice($.identifier, $.string_literal)))),
        ";"
      ),

    generic_arg_list: ($) => seq("<", commaSep($.expression), optional(","), ">"),

    for_comptime_item: ($) =>
      seq(
        "for",
        "comptime",
        field("binding", $.comptime_binding),
        "in",
        field("iter", $.expression),
        "{",
        repeat(choice($.export_item, $.for_comptime_item, $.comptime_if_top_item)),
        "}"
      ),

    comptime_if_top_item: ($) =>
      seq(
        "comptime",
        "if",
        field("condition", $.expression),
        "{",
        repeat(choice($.export_item, $.for_comptime_item, $.comptime_if_top_item)),
        "}",
        optional(
          seq(
            "else",
            "{",
            repeat(choice($.export_item, $.for_comptime_item, $.comptime_if_top_item)),
            "}"
          )
        )
      ),

    comptime_binding: ($) =>
      choice($.identifier, seq("(", commaSep1($.identifier), optional(","), ")")),

    graph_item: ($) =>
      seq(
        repeat($.attribute),
        "graph",
        field("name", $.identifier),
        optional($.generic_param_list),
        "(",
        repeat(choice($.graph_param, ",")),
        ")",
        optional(seq("->", $.type_expr)),
        $.block
      ),

    graph_param: ($) =>
      seq(
        field("name", $.identifier),
        ":",
        optional($.arg_role),
        $.type_expr
      ),

    rewrite_item: ($) =>
      seq(
        repeat($.attribute),
        "rewrite",
        field("name", $.identifier),
        "(",
        repeat(choice($.graph_param, ",")),
        ")",
        $.block
      ),

    block: ($) => seq("{", repeat($.statement), "}"),

    statement: ($) =>
      choice(
        $.let_statement,
        $.return_statement,
        $.if_statement,
        $.for_statement,
        $.once_block,
        $.comptime_if_stmt,
        $.comptime_for_stmt,
        $.assign_statement,
        $.expr_statement
      ),

    let_statement: ($) =>
      seq(
        "let",
        optional("mut"),
        field("name", $.identifier),
        optional(seq(":", $.type_expr)),
        "=",
        field("value", $.expression),
        ";"
      ),

    return_statement: ($) => seq("return", optional($.expression), ";"),

    if_statement: ($) =>
      seq(
        "if",
        field("condition", $.expression),
        $.block,
        optional(seq("else", choice($.if_statement, $.block)))
      ),

    for_statement: ($) =>
      seq(
        "for",
        field("var", $.identifier),
        "in",
        field("range", $.range_expression),
        $.block
      ),

    once_block: ($) => seq("once", $.block),

    comptime_if_stmt: ($) =>
      seq(
        "comptime",
        "if",
        field("condition", $.expression),
        $.block,
        optional(seq("else", choice($.comptime_if_stmt, $.block)))
      ),

    comptime_for_stmt: ($) =>
      seq(
        "comptime",
        "for",
        field("binding", $.comptime_binding),
        "in",
        field("iter", $.expression),
        $.block
      ),

    assign_statement: ($) =>
      seq(field("target", $.expression), "=", field("value", $.expression), ";"),

    expr_statement: ($) => seq($.expression, ";"),

    type_expr: ($) =>
      choice(
        $.dtype,
        seq("Tensor", "<", "[", commaSep($.expression), "]", ",", $.dtype, ">"),
        seq($.identifier, optional($.generic_arg_list))
      ),

    dtype: (_) =>
      choice(
        "bf16",
        "f16",
        "f32",
        "f64",
        "i8",
        "u8",
        "i16",
        "u16",
        "i32",
        "u32",
        "i64",
        "u64",
        "int8",
        "fp8_e4m3",
        "nvfp4",
        "mxfp8",
        "int4_g64",
        "int4_g32"
      ),

    expression: ($) =>
      choice(
        $.comptime_if_expr,
        $.comptime_eval_expr,
        $.ident_interp_expr,
        $.range_expression,
        $.binary_expression,
        $.unary_expression,
        $.call_expression,
        $.index_expression,
        $.list_literal,
        $.tuple_literal,
        $.dtype,
        $.boolean_literal,
        $.number_literal,
        $.string_literal,
        $.raw_string_literal,
        $.identifier
      ),

    comptime_if_expr: ($) =>
      prec.right(
        seq(
          optional("comptime"),
          "if",
          field("condition", $.expression),
          "{",
          field("then", $.expression),
          "}",
          "else",
          "{",
          field("else", $.expression),
          "}"
        )
      ),

    comptime_eval_expr: ($) => seq("comptime", "(", $.expression, ")"),

    ident_interp_expr: ($) => seq("ident", "(", $.expression, ")"),

    range_expression: ($) =>
      prec.left(
        1,
        seq(
          field("start", $.expression),
          choice("..=", ".."),
          field("end", $.expression)
        )
      ),

    binary_expression: ($) =>
      choice(
        ...[
          ["||", 2],
          ["&&", 3],
          ["==", 4],
          ["!=", 4],
          ["<", 4],
          ["<=", 4],
          [">", 4],
          [">=", 4],
          ["|", 5],
          ["^", 6],
          ["&", 7],
          ["<<", 8],
          [">>", 8],
          ["+", 9],
          ["-", 9],
          ["*", 10],
          ["/", 10],
          ["%", 10],
        ].map(([op, p]) =>
          prec.left(
            p,
            seq(field("lhs", $.expression), op, field("rhs", $.expression))
          )
        )
      ),

    unary_expression: ($) => prec(11, seq(choice("-", "!"), $.expression)),

    call_expression: ($) =>
      prec(
        12,
        seq(field("function", choice($.identifier, $.dtype)), $.arg_tuple)
      ),

    arg_tuple: ($) => seq("(", commaSep(choice($.kv_arg, $.expression)), optional(","), ")"),

    kv_arg: ($) => seq($.identifier, "=", $.expression),

    index_expression: ($) =>
      prec(
        12,
        seq(
          field("object", $.expression),
          "[",
          commaSep1($.expression),
          "]"
        )
      ),

    list_literal: ($) => seq("[", commaSep($.expression), optional(","), "]"),

    tuple_literal: ($) => seq("(", commaSep($.expression), optional(","), ")"),

    boolean_literal: (_) => choice("true", "false"),

    number_literal: (_) =>
      token(
        choice(
          /0x[0-9a-fA-F_]+/,
          /[0-9][0-9_]*\.[0-9_]+([eE][+-]?[0-9_]+)?/,
          /[0-9][0-9_]*[eE][+-]?[0-9_]+/,
          /[0-9][0-9_]*/
        )
      ),

    string_literal: ($) =>
      seq(
        '"',
        repeat(
          choice(
            $.string_escape,
            $.string_interpolation,
            $.string_content
          )
        ),
        '"'
      ),

    string_escape: (_) => token.immediate(/\\["\\nrt0]/),

    string_interpolation: (_) => token.immediate(/\{[^{}"\n]+\}/),

    string_content: (_) => token.immediate(/[^"\\{]+|\{\{|\}\}/),

    raw_string_literal: (_) =>
      token(
        choice(
          seq('r"', /[^"]*/, '"'),
          seq('r#"', repeat(choice(/[^"]/, /"[^#]/)), '"#'),
          seq('r##"', repeat(choice(/[^"]/, /"[^#]/, /"#[^#]/)), '"##')
        )
      ),

    identifier: (_) => /[A-Za-z_][A-Za-z0-9_]*/,

    line_comment: (_) => token(seq("//", /[^\n]*/)),

    block_comment: (_) => token(seq("/*", /[^*]*\*+([^/*][^*]*\*+)*/, "/")),
  },
});

function commaSep(rule) {
  return optional(commaSep1(rule));
}

function commaSep1(rule) {
  return seq(rule, repeat(seq(",", rule)));
}
