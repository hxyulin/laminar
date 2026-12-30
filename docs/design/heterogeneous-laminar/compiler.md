# Compiling a Laminar subset in Laminar

The [subset compiler](../../../examples/host/bootstrap.lam) reads its own source and emits executable word instructions. The [map compiler](../../../examples/host/map_compiler.lam) is another program in that subset. Try both from the repository root.

```sh
laminar host examples/host/bootstrap.lam --bootstrap
laminar host examples/host/map_compiler.lam --map-source 'map i in 0..N { x[i] * 3 + i }' --input '[2,4,6]'
```

The first command checks three compiler stages. The second compiles a map and runs it on the CPU, producing `[6,13,20]`. By default the Rust frontend produces the first stage. A [saved compiler](#rebuild-from-a-saved-compiler) can replace it. The [Laminar verifier](#verify-bytecode-in-laminar) checks the sequential instructions. The [Laminar lowerer](#rebuild-the-frontend-and-keel-lowerer) can produce Keel IR for these passes, the [general lexer](#tokenize-kernel-source-in-laminar) and the [module parser](#parse-module-declarations-in-laminar). Rust still supplies independent verification and lowering checks, initial native images, checked storage, the CLI, the remaining parser and the kernel backends.

## Source locations

A [postfix check](delivery.md#5c-postfix-compiler-and-host-checks) on `"2   +"` fails with `stack underflow at index 1 (byte 4)`. The index counts instructions after removing spaces. The byte offset counts from the start of the original UTF-8 input. A final depth error points to the original input length, even if compaction removed every byte. Direct word input has no source byte.

The [diagnostic](../../../crates/laminar-core/src/lang/host/integer/diagnostic.rs) exposes `message`, `index`, `source_byte` and `value`. Rust callers can recover it with `error.downcast_ref::<IntegerDiagnostic>()`. Each compaction along the checked value's path filters the previous positions in order. A failure withholds the output.

## Checked host programs

Sequential entries take a byte slice and return owned words. Declare owned vectors in the entry prefix. [Word functions and locals](bootstrap-source.md#functions-and-lexical-scopes) support recursive calls, block scope and early returns. Byte reads widen to `u32`. Comparisons return zero or one. Arithmetic, indexing, writes and pushes are checked. A numeric `ensure(condition, code, position)?` can identify the offending byte in the compiler input separately from the position of the check in the compiler itself.

The [token example](../../../examples/host/token_spans.lam) declares a fieldless enum, a record with a tag and two words, and a `Vec::<Token>::new()`. A push reserves all fields together. Indexing a field uses the record index. The length counts records. Calling `into_words()` emits fields in declaration order, with enum tags numbered from zero.

```sh
laminar host examples/host/token_spans.lam --input '" 12+3 *"'
laminar host examples/host/vocabulary.lam --input '"banana"'
laminar host examples/host/lane_loop.lam --input '[0,5]'
```

The token example produces `[0,1,2,1,3,1,0,4,1,2,6,1]`. The first three words describe a number starting at byte 1 with length 2. The [vocabulary example](../../../examples/host/vocabulary.lam) creates its own CPU and uses [parallel word operations](parallel.md) to return `[97,98,110]`.

The [lane loop](../../../examples/host/lane_loop.lam) runs inside an integer kernel. Each lane owns an accumulator and updates it in a `for j in 0..K` loop. The upper bound must be a literal from 0 through 64. This example adds 0, 1, 2 and 3 to each input, producing `[6,11]`. Named CPU kernels use Keel by default on supported platforms. The [device tests](../../../crates/laminar-runtime/tests/host_lane_loop.rs) also exercise Metal.

### Native execution

The default CLI runs sequential programs through Keel on Apple Silicon macOS and x86-64 Linux. This includes the compiler loaded by `--compiler-bytecode`. Use `--plan` to see the selected backend. Builds without Keel and other platforms use the [reference VM](../../../crates/laminar-core/src/lang/host/sequential/vm.rs). A Keel compilation failure stops the command.

```sh
laminar host examples/host/bootstrap.lam --plan 128
laminar host examples/host/functions.lam --emit-keel
```

The [verifier](../../../crates/laminar-core/src/lang/host/sequential/mod.rs) derives block boundaries, local counts, operand heights, consumed operands and result types from the instruction triples. Loading a saved compiler repeats those checks. The [Keel lowerer](../../../crates/laminar-keel/src/words/lower.rs) emits native arithmetic, branches, budget checks and calls. Each block tail-calls its successor. A helper saves the continuation and result address in a private frame. Borrowed arguments carry slot numbers. The [storage service](../../../crates/laminar-core/src/lang/host/sequential/storage.rs) checks accesses, manages vector growth, handles source checks and runs explicit CPU library calls.

Rust callers can keep a [`WordExecutable`](../../../crates/laminar-runtime/src/host/mod.rs) across calls. The [differential tests](../../../crates/laminar-runtime/tests/host_native_words.rs) compare its output and error locations with the VM. The standalone Rust output from `--emit-rust` embeds the VM.

### Limits

Each invocation starts with fresh storage. Both `WordExecutable::run_with_limits` and `WordProgram::run_with_limits` accept `WordLimits`. The defaults are 250,000,000 instructions and 4,194,304 live words across owned vectors. These limits count logical vector lengths and retired instructions. They exclude input storage, allocator overhead and temporary work inside library calls. They do not impose a wall-clock or process memory limit.

## Bounded Metal execution

The [optimizer](../../../crates/laminar-core/src/lang/host/integer/optimization.rs) recognizes a three-stage pipeline on one explicit `Gpu::new(0)?` executor. A map marks bytes with binary flags. Stable compaction selects bytes from that same input. A final map encodes the selected bytes into words. The marker must produce a literal zero or one, possibly through nested `select` expressions. Neither map may contain a lane loop.

The [runtime](../../../crates/laminar-runtime/src/host/integer/bounded.rs) reserves capacity for the original input length. It scans the flags in place and fuses scatter with encoding. A selected lane writes at its inclusive prefix minus one. The host reads the count only after the consumer runs. It checks errors in stage order and exposes only the live prefix. This trades spare capacity for one fewer host readback. Dispatches remain synchronous.

Use `--plan N` or `HostExecutable::uses_bounded_metal_plan()` to inspect the decision. Other graphs keep staged execution. [Parity tests](../../../crates/laminar-runtime/tests/host_bounded.rs) compare results and failures against `HostExecutable::compile_staged_integer`. The [placement API](placement.md) optionally chooses between two explicitly compiled entries using caller-supplied costs and memory budgets. Ordinary calls respect the declared executor.

## Tools and plans

```sh
laminar check --host-entry main examples/host/*.lam
laminar fmt --host-entry main --check examples/host/*.lam
laminar symbols --host-entry main -p examples/host/postfix.lam --json
laminar expand --host-entry main examples/host/postfix.lam --kernel encode
laminar host examples/host/token_spans.lam --emit-plan > /tmp/laminar_tokens.json
laminar host /tmp/laminar_tokens.json --load-plan --input '"12 +"'
```

Host tooling selects the entry explicitly. Formatting with `--write` refuses to discard comments. A [version 1 plan](../../../crates/laminar-core/src/lang/host/artifact.rs) stores the source text, entry and derived metadata as JSON. Loading rebuilds the checked program and rejects unknown versions or mismatched metadata. Anyone can edit the source and regenerate the plan. Treat a plan like source code.

For repeated calls, keep an [IntegerPlanCache](../../../crates/laminar-runtime/src/host/plan_cache.rs) on the calling thread. It keys compiled executables by exact source, entry and staging mode. It evicts the least recently used entry at capacity. Existing handles survive eviction. Device handles and compiled images stay in the process.

## Bootstrap

1. The [Rust seed](../../../crates/laminar-core/src/lang/host/sequential/parse.rs) compiles the subset compiler to stage one.
2. Stage one reads the same source bytes to build stage two. Stage two repeats the process to build stage three.
3. The command compares the exact opcode, argument and byte offset of each instruction across all three stages. Both rebuilt compilers must also compile a separate program to the same code as Rust and execute it successfully.

### Rebuild from a saved compiler

Create a compiler snapshot with the Rust seed once. The following two commands after that snapshot use the saved compiler for all source parsing, including the separate test program.

```sh
compiler=examples/host/bootstrap.lam
laminar host "$compiler" --emit-bytecode > /tmp/laminar_seed.json
laminar host "$compiler" --compiler-bytecode /tmp/laminar_seed.json --bootstrap
laminar host "$compiler" --compiler-bytecode /tmp/laminar_seed.json --emit-bytecode > /tmp/laminar_next.json
cmp /tmp/laminar_seed.json /tmp/laminar_next.json
```

The comparison expects unchanged source bytes. With changed source, compare the rebuilt stages to one another. When extending the syntax, implement the new grammar in the previous subset first. Use that intermediate compiler to build the refactored source. The verifier and execution backend must understand the new opcodes before running that output.

On a Keel build, compare the generated IR across two independent processes. The IR contains symbolic function names and receives the storage service at invocation. The comparison excludes loaded machine addresses.

```sh
laminar host "$compiler" --compiler-bytecode /tmp/laminar_seed.json --emit-keel > /tmp/laminar_second.keel
laminar host "$compiler" --compiler-bytecode /tmp/laminar_next.json --emit-keel > /tmp/laminar_third.keel
cmp /tmp/laminar_second.keel /tmp/laminar_third.keel
```

The [bootstrap script](../../../scripts/bootstrap.sh) builds three stages of the subset compiler, verifier, [general lexer](#tokenize-kernel-source-in-laminar) and [module parser](#parse-module-declarations-in-laminar) in a fresh directory. It compares their JSON byte for byte and runs the vocabulary and [multi-file examples](#compile-multiple-files) with stage three. It checks operator precedence in a separate dimension expression and parses a `#[pdl]` attribute. It also checks a graph signature with two outputs, a call with a symbolic attribute, a [complete graph](#parse-complete-graphs-in-laminar), a rewrite rule, a function, a codec, a generic template and an export. It checks that [top-level dispatch](#select-the-top-level-grammar-in-laminar) identifies a template after a leading attribute. It exercises the [kernel grammar](#parse-concrete-kernels-in-laminar) with a header, a three-axis grid and an inline CPU target. It checks scalar operator precedence in a map assignment and both bounds of a row reduction. It also checks a clamp with a signed bound and a tuning constraint that reads a target property. Stages two and three each parse an imported map kernel and pass it to the Keel emitter. The script compares the resulting IR byte for byte. It also compares CPU source for a generic GEMM with a tile epilogue and a generic block kernel with shared and local arrays. Both examples use the rebuilt frontend at each stage. An invalid export checks that both stages report division by zero at the same source location before reaching a later unmatched brace. Neither stage may emit partial source. A separate block kernel selects its shared array size in a compile-time branch. The other arm would divide by zero if the compiler evaluated it.

The script then uses the rebuilt lexer and parser to check the standard library, its formatting and a module reached through two paths. It uses the release CLI by default. Set `LAMINAR_BIN` to select another compatible runtime.

```sh
scripts/bootstrap.sh /tmp/laminar_seed.json > /tmp/laminar_rebuilt.json
cmp /tmp/laminar_next.json /tmp/laminar_rebuilt.json
```

Use a separate output path so shell redirection preserves the input snapshot. For a syntax change, pass intermediate compiler sources after the snapshot in build order. Each source must be readable by the compiler before it. Save the intermediate source before adopting new syntax in the compiler itself. An older snapshot may need this step to read today's compiler. Executing a compiler that uses `pop` or `truncate` requires a VM supporting opcodes 53 through 56.

### Verify bytecode in Laminar

The [verifier](../../../host/compiler/verify.lam) runs on both the VM and Keel. Build it with a saved compiler, then use it to check the compiler snapshot and a new program.

```sh
laminar host host/compiler/verify.lam --compiler-bytecode /tmp/laminar_rebuilt.json --emit-bytecode > /tmp/laminar_verify.json
laminar host examples/host/functions.lam --compiler-bytecode /tmp/laminar_rebuilt.json --verifier-bytecode /tmp/laminar_verify.json --input '[12,18,30]'
```

The result is `[12,6,6]`. The CLI checks the initial verifier with Rust before running it. The verifier then checks its own snapshot. It checks the saved lowerer when present, the saved compiler and all host bytecode that the compiler produces. This includes the separate program in `--bootstrap`. Omitting `--verifier-bytecode` selects the Rust verifier alone. A failed Laminar check stops the command.

The verifier reads every function, including unreachable bodies. It checks declarations and call signatures before relying on slot types. It keeps each borrow active until its call consumes the argument. A branch may only target a statement with the same chain of bindings. Two sibling scopes can have the same depth and still require different bindings.

The [runtime adapter](../../../crates/laminar-runtime/src/host/verification.rs) sends two little-endian u32 words followed by the unmodified instruction triples. The header is `[0, 0]` for a snapshot or `[1, source_length_in_bytes]` for freshly compiled code. Only the latter requires each source position to fall within the input. The verifier checks source positions after instruction validity.

| Reply | Payload |
| --- | --- |
| `0` | Six words per instruction giving operand count before execution, consumed count, result tag, low and high halves of the local count, and a block-start flag |
| `1` | Error message as one UTF-8 byte per word, including the offending program byte where available |

Result tags 0 through 4 mean no result, a word, a byte slice, a word slice and an exclusive word vector, respectively. Parameter declarations use sparse indices so even a large unused signature takes space proportional to its instructions. The local count includes parameters and can exceed a single u32.

The adapter installs the Laminar effects only if Rust independently derives exactly the same values. Rejections must match the complete Rust diagnostic. See the [differential tests](../../../crates/laminar-runtime/tests/host_verification.rs), [malformed verifier replies](../../../crates/laminar-runtime/tests/host_verifier_bridge.rs) and [saved compiler tests](../../../crates/laminar-cli/tests/host_verifier.rs). One verifier invocation allows one billion instructions and 16,777,216 live vector words.

### Rebuild the frontend and Keel lowerer

On a Keel build, use the previous compiler snapshot to rebuild [the frontend](../../../examples/host/bootstrap.lam), [the verifier](#verify-bytecode-in-laminar), [the general lexer](#tokenize-kernel-source-in-laminar), [the module parser](#parse-module-declarations-in-laminar) and [the Keel lowerer](../../../host/compiler/keel.lam).

```sh
scripts/bootstrap.sh --native /tmp/laminar_seed.json > /tmp/laminar_rebuilt.json
laminar host host/compiler/verify.lam --compiler-bytecode /tmp/laminar_rebuilt.json --emit-bytecode > /tmp/laminar_verify.json
laminar host host/compiler/keel.lam --compiler-bytecode /tmp/laminar_rebuilt.json --verifier-bytecode /tmp/laminar_verify.json --emit-bytecode > /tmp/laminar_lowerer.json
laminar host examples/host/functions.lam --compiler-bytecode /tmp/laminar_rebuilt.json --verifier-bytecode /tmp/laminar_verify.json --lowerer-bytecode /tmp/laminar_lowerer.json --input '[12,18,30]'
```

The result is `[12,6,6]`. To inspect the generated IR, replace `--input '[12,18,30]'` with `--emit-keel`. Keep the snapshots used by this command together. The script writes only the rebuilt frontend snapshot to stdout.

1. The previous compiler reads the new frontend source. This first stage understands [quoted text](bootstrap-source.md#quoted-text) and can compile the verifier, Keel lowerer, general lexer and module parser.
2. With `--lowerer-bytecode`, Rust produces an initial image of the saved lowerer. That image lowers its own bytecode. The resulting native lowerer produces IR for the verifier, the saved frontend and any programs it executes.
3. The script rebuilds all five passes twice. It compares all three bytecode snapshots of each pass, including source offsets. It also compares stage-two and stage-three Keel text exactly. It runs the vocabulary and multi-file examples with the final stage.

The lowerer accepts little-endian u32 instruction triples. It computes reachable functions, block boundaries, stack effects, frame size and Keel instructions directly. Its output starts with the frame size in 64-bit slots, followed by one UTF-8 byte per word. The bootstrap accepts verified bytecode only. The [native adapter](../../../crates/laminar-keel/src/words.rs) checks the frame size and emitted text against Rust before JIT compilation. Keel's SSA verifier alone cannot establish the private frame and callback memory contracts. A mismatch stops the build. The initial image and this independent check still require Rust lowering.

Each lowering invocation has a separate budget of one billion instructions and 16,777,216 live vector words. The [runtime tests](../../../crates/laminar-runtime/tests/host_lowerer.rs) cover self-lowering, running the rebuilt frontend and rejecting corrupted output. The [execution tests](../../../crates/laminar-runtime/tests/host_native_words.rs) compare checked native code with the VM.

### Tokenize kernel source in Laminar

The [general lexer](../../../host/compiler/lexer.lam) reads UTF-8 kernel source. Build a snapshot with the [rebuilt subset compiler](#rebuild-from-a-saved-compiler). The same snapshot works with Keel and the CPU interpreter.

```sh
laminar host host/compiler/lexer.lam --compiler-bytecode /tmp/laminar_rebuilt.json --emit-bytecode > /tmp/laminar_lexer.json
laminar check --lexer-bytecode /tmp/laminar_lexer.json stdlib/*.lam stdlib/core/*.lam
laminar fmt --check --lexer-bytecode /tmp/laminar_lexer.json stdlib/*.lam stdlib/core/*.lam
```

Use file paths with `--lexer-bytecode`. For `symbols` you can also pass a directory with `--path` or omit it to search the local or embedded standard library. Omit `--check` from `fmt` to print formatted source. The option conflicts with `--write`, `--stdlib` and `--host-entry`. You can add `--verifier-bytecode` and, on Keel builds, `--lowerer-bytecode` to `check`, `fmt`, `expand`, `symbols` and [file-based emission](#emit-kernels-with-a-saved-frontend). Other invocations keep the Rust lexer.

The parser uses the selected lexer for imported files, sibling preludes and generated fragments. Import discovery and parsing share each file's tokens. Lexer failures stop parsing. With the lexer alone, Rust still parses the tokens. Add the [module parser](#parse-module-declarations-in-laminar) to parse dependencies, preludes, [types](#parse-types-and-dimensions-in-laminar) and [kernel declarations](#parse-kernel-declarations-in-laminar) in Laminar.

The [runtime](../../../crates/laminar-runtime/src/host/lexer.rs) accepts a zero status followed by records of the form `[kind, line, column, start, end, payload_length, ...payload]`. The final record is EOF. Lines and Unicode scalar columns start at one. Byte ranges start at zero and exclude the end. Identifiers come from the source range. Integer payloads hold the low and high words of a u64. Strings carry decoded UTF-8 bytes. Floats carry normalized decimal text for Rust to convert to f64. A failure returns `[1, line, column, ...message_bytes]`.

Each call allows one billion instructions and 16,777,216 live vector words. Use a trusted lexer snapshot. The runtime checks token order, positions and payloads. It relies on the lexer to identify gaps between tokens. [Differential tests](../../../crates/laminar-runtime/tests/host_lexer.rs) compare tokens and diagnostics with Rust. [Parser tests](../../../crates/laminar-core/tests/parser_tokenizer.rs) and [CLI tests](../../../crates/laminar-cli/tests/general_lexer.rs) exercise nested calls and error propagation.

### Parse module declarations in Laminar

The [module parser](../../../host/compiler/parser.lam) handles `mod name;`, `import "path";` and backend `prelude` definitions. The `--parser-bytecode` option requires `--lexer-bytecode`. Build the [lexer snapshot](#tokenize-kernel-source-in-laminar) first. The parser entry uses thirty-three modules for [definitions](../../../host/compiler/parser/definitions.lam), [generics](../../../host/compiler/parser/generics.lam), [graphs](../../../host/compiler/parser/graphs.lam), [kernels](../../../host/compiler/parser/kernels.lam), [scalar bodies](../../../host/compiler/parser/scalars.lam), [epilogues and tuning](../../../host/compiler/parser/clauses.lam), [schedules](../../../host/compiler/parser/schedules.lam), [descriptors](../../../host/compiler/parser/descriptors.lam), [tile expressions](../../../host/compiler/parser/tiles.lam), [block statements](../../../host/compiler/parser/blocks.lam), [bindings](../../../host/compiler/parser/bindings.lam), [generic reads](../../../host/compiler/parser/block_calls.lam), [block expressions](../../../host/compiler/parser/block_exprs.lam), [block control flow](../../../host/compiler/parser/block_flow.lam), [memory statements](../../../host/compiler/parser/block_memory.lam), [tile and matrix statements](../../../host/compiler/parser/block_tiles.lam), [tile views](../../../host/compiler/parser/block_views.lam), [block helpers](../../../host/compiler/parser/block_helpers.lam), [inline bindings](../../../host/compiler/parser/inline.lam), [call planning](../../../host/compiler/parser/inline_plan.lam), [higher-order arguments](../../../host/compiler/parser/signatures.lam), [binary constants](../../../host/compiler/parser/constant.lam), [compile-time values](../../../host/compiler/parser/values.lam), [generic specialization](../../../host/compiler/parser/specialize.lam), [template text](../../../host/compiler/parser/text.lam), [token expansion](../../../host/compiler/parser/expand.lam), [template assembly](../../../host/compiler/parser/assemble.lam), [type checks](../../../host/compiler/parser/typecheck.lam), [rewrite and tuning rules](../../../host/compiler/parser/rules.lam), [scalar body checks](../../../host/compiler/parser/bodies.lam), [descriptor checks](../../../host/compiler/parser/specs.lam), [schedule checks](../../../host/compiler/parser/limits.lam), [uniformity checks](../../../host/compiler/parser/uniform.lam) and [barrier synthesis](../../../host/compiler/parser/barriers.lam). Compile the thirty-five files into one snapshot. Then run these commands from the repository root.

```sh
laminar host host/compiler/parser.lam --module host/compiler/parser/definitions.lam --module host/compiler/parser/generics.lam --module host/compiler/parser/graphs.lam --module host/compiler/parser/kernels.lam --module host/compiler/parser/scalars.lam --module host/compiler/parser/clauses.lam --module host/compiler/parser/schedules.lam --module host/compiler/parser/descriptors.lam --module host/compiler/parser/tiles.lam --module host/compiler/parser/blocks.lam --module host/compiler/parser/bindings.lam --module host/compiler/parser/block_calls.lam --module host/compiler/parser/block_exprs.lam --module host/compiler/parser/block_flow.lam --module host/compiler/parser/block_memory.lam --module host/compiler/parser/block_tiles.lam --module host/compiler/parser/block_views.lam --module host/compiler/parser/block_helpers.lam --module host/compiler/parser/inline.lam --module host/compiler/parser/inline_plan.lam --module host/compiler/parser/signatures.lam --module host/compiler/parser/constant.lam --module host/compiler/parser/values.lam --module host/compiler/parser/specialize.lam --module host/compiler/parser/text.lam --module host/compiler/parser/expand.lam --module host/compiler/parser/assemble.lam --module host/compiler/parser/typecheck.lam --module host/compiler/parser/rules.lam --module host/compiler/parser/bodies.lam --module host/compiler/parser/specs.lam --module host/compiler/parser/limits.lam --module host/compiler/parser/uniform.lam --module host/compiler/parser/barriers.lam --compiler-bytecode /tmp/laminar_rebuilt.json --emit-bytecode > /tmp/laminar_parser.json
laminar check --lexer-bytecode /tmp/laminar_lexer.json --parser-bytecode /tmp/laminar_parser.json stdlib/core/mod.lam
laminar fmt --check --lexer-bytecode /tmp/laminar_lexer.json --parser-bytecode /tmp/laminar_parser.json stdlib/*.lam stdlib/core/*.lam
```

The parser reads one token stream per file. It tracks nesting so declarations inside bodies do not trigger imports. It records syntax errors at the opening keyword and keeps scanning. The [loader](../../../crates/laminar-core/src/lang/parser/mod.rs) follows valid modules first, then imports. The dispatcher reports a stored error only when it reaches that declaration. This preserves the order of dependency, attribute and syntax diagnostics. A failed pass or a missing result stops parsing.

The [adapter](../../../crates/laminar-runtime/src/host/parser.rs) sends one byte per token using the lexer tags, including EOF. An identifier tag is followed by the ASCII name and a zero byte. The reply starts with the parser version. Versions `1` through `29` share the same module record format. Each record contains four words, `[kind, start, position, issue]`. Token indices start at zero. For success, `issue` is zero and `position` points just past the declaration. For errors it points at the offending token. The adapter checks the records and obtains paths and prelude text from the original tokens. Use a trusted parser snapshot because it selects which declarations the loader follows.

Rust still resolves filesystem paths, detects cycles, applies attributes and merges modules. The [runtime tests](../../../crates/laminar-runtime/tests/host_parser.rs) compare the resulting modules and errors with the Rust parser. The [frontend tests](../../../crates/laminar-core/tests/parser_frontend.rs) check that discovery and parsing consume the same results.

### Parse types and dimensions in Laminar

Starting with version 2, the [parser](../../../host/compiler/parser.lam) handles module and graph-local type aliases, named references, tensor and shorthand buffer types, and symbolic dimensions. Use the same [saved lexer and parser](#parse-module-declarations-in-laminar) for graph files.

```sh
laminar check --lexer-bytecode /tmp/laminar_lexer.json --parser-bytecode /tmp/laminar_parser.json stdlib/graphs.lam
```

For example, the parser reads both the declaration of `Rows` and the use of `Rows<N>` in this graph.

```lam
type Rows<N> = Tensor<[ceil_div(N + 1, 2), 8], bf16>;
graph sum<N: dim = 15>(x: Rows<N>, y: Rows<N>) -> Rows<N> {
    type Output = Rows<N>;
    let result: Output = x + y;
    return result;
}
```

The CLI probes the snapshot with an empty module. Version 1 delegates types to Rust. Versions 2 through 11 use the Laminar grammar for types and dimensions, including launch grids, graph attributes and expanded kernels. A failed probe or a failed type request stops parsing.

The [runtime](../../../crates/laminar-runtime/src/host/parser/types.rs) sends `255`, a request code and tokens starting at the current cursor. It starts with up to 16 tokens followed by EOF. When parsing reaches the temporary EOF it doubles the window until the next token or the real EOF resolves the result. This avoids copying the rest of the file for each parameter.

The reply begins with `[2, position, issue]`. A zero issue marks success and the position gives the number of tokens consumed. An error points to the offending token. Each following pair identifies a syntax event and its token index. Dimension operators follow their operands. For `M + N * 2`, the events describe `M N 2 * +`. The adapter checks the token references and builds the tree with the original u64 values and source locations.

Rust still maps role and encoding names to native types, validates quantization formats and group sizes, resolves aliases and checks types. The [parser tests](../../../crates/laminar-runtime/tests/host_parser.rs) compare trees and diagnostics with Rust. The [callback tests](../../../crates/laminar-core/tests/parser_types.rs) cover imports, expansions, rewrites and invalid replies. Rust callers constructing `Frontend` can use `types: None` to keep the reference type parser.

### Parse kernel declarations in Laminar

Starting with version 3, the [saved parser](#parse-module-declarations-in-laminar) reads `doc`, `entry`, `op_doc`, `pdl` and `occupancy` attributes. It parses symbolic dimension lists on kernels and graphs. It also parses kernel parameter lists, including layout and mutability modifiers, nested buffer types and quoted scalar types. The same `check` and `fmt` commands work with every supported version. With versions 1 and 2, Rust handles these declarations.

For example, in this signature the scalar `n` must stay between the two buffers in the generated calling convention.

```lam
#[doc("Scale a row")]
kernel scale<N: dim = 64>(act x: f32[N], param n: u32, out y: f32[N])
```

The [adapter](../../../crates/laminar-runtime/src/host/parser/declarations.rs) uses the same growing token window as type requests. Modes 5, 6 and 7 request attributes, kernel parameters and dimension lists respectively. The reply starts with `[3, position, issue, site]`. On success, `position` is the first unconsumed token and both `issue` and `site` are zero. A failure can point back to an earlier token in `site`. For example, a duplicate occupancy field points to the repeated name after its value has been parsed. An overflow in that value takes precedence.

Event pairs identify original tokens. A buffer embeds the existing type events with indices relative to the full parameter list. The adapter checks the token references and converts values to their native widths. Rust assembles the kernel ABI and checks how attributes apply to each item. Version 11 embeds dimension and parameter lists in the [concrete kernel header](#parse-concrete-kernels-in-laminar). Rust callers can set `Frontend.declarations` to `None` to use the reference grammar. The [callback tests](../../../crates/laminar-core/tests/parser_declarations.rs) cover argument order and nested inputs. The [CLI tests](../../../crates/laminar-cli/tests/general_lexer.rs) check that failures in a selected pass reach the caller.

### Parse graph signatures, bindings and returns in Laminar

Version 4 of the [saved parser](#parse-module-declarations-in-laminar) recognizes graph input roles, single and tuple outputs, optional annotations on `let` bindings and single or tuple `return` statements. Use the [same commands](#parse-types-and-dimensions-in-laminar) as for type aliases. With earlier snapshots Rust handles the lists.

```lam
type Row<N> = Tensor<[N], f32>;
graph pair<N: dim = 8>(x: Row<N>, y: act Row<N>) -> (Row<N>, Row<N>) {
    type Local = Row<N>;
    let sum: Local = x + y;
    return (sum, x);
}
```

Here the signature can use the module alias `Row`. The binding can also use the graph-local alias `Local`. The [adapter](../../../crates/laminar-runtime/src/host/parser/graph.rs) passes each complete reference to the [Rust resolver](../../../crates/laminar-core/src/lang/parser/graph.rs) in source order. An unknown input alias therefore takes precedence over a syntax error in a later output. With version 4, Rust checks statement order and type-checks the graph.

| Request | First token | Last token consumed |
| --- | --- | --- |
| 8, signature | Input list `(` | Last output type or the closing `)` of the output tuple |
| 9, bindings | First token after `let` | `=` |
| 10, return values | First token after `return` | `;` |

The reply starts with `[4, position, issue]`. The position counts consumed tokens on success and identifies the offending token on failure. Event pairs refer to token indices within the request. Each completed type ends with a boundary event pointing one token past the type. A partial type can still carry an earlier encoding error. Rust callers can set `Frontend.graph` to `None` to use the reference grammar.

### Parse graph expressions in Laminar

Version 5 of the [saved parser](#parse-module-declarations-in-laminar) reads the right-hand side of a graph `let` statement through its semicolon. In this example the first expression passes two tensors and two named attributes to `rms_norm`. The second calls `add` and records the original `+` for formatting. The parser handles `*` the same way for `mul`.

```lam
type Act<B, H> = Tensor<[B, H], bf16>;

graph residual<B: dim = 1, H: dim = 128>(
    x: Act<B, H>,
    skip: Act<B, H>,
    w: weight Tensor<[H], bf16>,
) -> Act<B, H> {
    let h = rms_norm(x, w, eps = 1e-6, one_plus_weight = true);
    let y = h + skip;
    return y;
}
```

The same attribute grammar runs inside rewrite patterns. It recognizes strings, floats, booleans, encodings, `BlockQuant` and symbolic dimensions. For example, `dtype = f32` selects an encoding and `top_k = ceil_div(N + 1, 2)` produces a dimension expression. Negative numbers retain the reference parser's conversion through `f32`.

Request 11 reads a graph expression. Request 12 reads a single attribute value and leaves the following delimiter for the rewrite parser. Replies start with `[5, position, issue, site]`. The [Laminar parser](../../../host/compiler/parser.lam) records the end of each complete value. If an attribute occurs twice, it reads the second value before reporting the repeated key. The [adapter](../../../crates/laminar-runtime/src/host/parser/graph/expressions.rs) checks token references and converts values in source order so errors such as an overflowing group size still take precedence.

Through version 8, Rust decides which graph statement to parse next. Rust type-checks and lowers the graph in every version. Versions 1 through 4 use the [Rust expression parser](../../../crates/laminar-core/src/lang/parser/expressions.rs). Rust callers can select it with `Frontend.expressions` set to `None`. The [callback tests](../../../crates/laminar-core/tests/parser_expressions.rs) exercise imported graphs and nested rewrite patterns.

### Parse rewrite rules in Laminar

Version 6 reads an entire rewrite rule in one request. Each pattern call has its own attribute names. The calls on opposite sides of the arrow below can both use `eps`. Repeating `eps` within the same call is an error.

```lam
#[doc("Fuse the residual add with RMS normalization.")]
rewrite fuse(
    x: Tensor<[B, H], bf16>,
    y: Tensor<[B, H], bf16>,
    w: weight Tensor<[H], bf16>,
    eps: f32,
) {
    add(y, rms_norm(x, w, eps = eps, one_plus_weight = true))
        => post_norm_add_rmsnorm(y, x, w, eps = eps)
        where max_abs_err <= 1e-2 && (dtype(x) == bf16 || rank(x) == 2);
}
```

Request 13 begins at `rewrite` and consumes the closing brace. The reply starts with `[6, position, issue, site]`. Pairs of event tags and token indices describe typed parameters, variables, nested calls, the arrow and the optional guard. Attribute values use the same events as [graph expressions](#parse-graph-expressions-in-laminar). Each guard operator follows its operands. Both operators associate to the left and `&&` binds more tightly than `||` unless parentheses change the grouping.

The [runtime](../../../crates/laminar-runtime/src/host/parser/graph/rewrites.rs) constructs the rule and derives its tolerance from the guard, defaulting to `1e-5`. Rust validates outer attributes and attaches the documentation. Versions 1 through 5 keep the [Rust rule parser](../../../crates/laminar-core/src/lang/parser/rewrites.rs). Version 5 still delegates individual attribute values to Laminar. A failed version 6 request stops parsing. The [frontend tests](../../../crates/laminar-core/tests/parser_rewrites.rs) cover imported rules and invalid token counts.

### Parse functions and codecs in Laminar

Version 7 of the [saved parser](#parse-module-declarations-in-laminar) handles ordinary, `uniform` and `comptime` functions. It reads the documentation, parameters and return type. It matches the closing brace of the body across nested scopes. In a codec it reads fields, companion buffers and associated functions. A codec can refer to a compile-time function defined above it.

```lam
comptime fn width(bits: u32) -> u32 { 32 / bits }

codec Packed {
    storage: u32,
    group_size: width(4) * 2,
    elems_per_word: width(4),
    companions: (meta scale: f32,),
    fn decode(x: f32) -> f32 { x }
    uniform fn barrier() { sync(); }
}
```

The example yields a group size of 16 and eight elements per word. The [Laminar grammar](../../../host/compiler/parser/definitions.lam) locates each constant expression. The [runtime](../../../crates/laminar-runtime/src/host/parser/definitions.rs) checks the extent against the Rust evaluator with the current module's functions and codecs. Rust also checks types and staging rules. It preserves the original source for later body parsing and expansion.

Requests 14 and 15 start at the first attribute or keyword of a function or codec. Replies start with `[7, position, issue, site]`. Each event pairs a tag with a token index. Codec methods use the function events within the same reply. These requests extend the input tags with 37 for unsigned suffixes, 38 for `usize` and 39 for signed suffixes or a hexadecimal continuation. The original tokens retain the values and spans. An error in a partial definition still reports the first invalid type, constant or duplicate name encountered before the syntax error.

Versions 1 through 6 retain the [Rust parser](../../../crates/laminar-core/src/lang/v2/parse.rs) for these definitions. The [comparison tests](../../../crates/laminar-runtime/tests/host_definitions.rs) cover both paths. A rejected version 7 definition stops the command.

### Parse generic kernels and exports in Laminar

Version 8 of the [saved parser](#parse-module-declarations-in-laminar) reads generic parameters and their defaults, including function signatures. It also reads groups of exports inside `for comptime` and `comptime if`. This example expands to `accumulate_bf16_2` and `accumulate_f32_3`.

```lam
#[doc("Sum {Steps} steps using {T}.")]
kernel accumulate<T: dtype, comptime Steps: u32 = 1>(
    act x: T,
    out y: T,
    param n: u32,
) {
    map i in 0..n {
        let mut value = x[i];
        comptime for step in 0..Steps {
            value = value + f32(step);
        }
        y[i] = value;
    }
}

for comptime (T, Count) in [(bf16, 2), (f32, 3)] {
    comptime if Count > 1 {
        export accumulate<T, Count> as "accumulate_{T}_{Count}";
    }
}
```

The [generic grammar](../../../host/compiler/parser/generics.lam) runs during declaration parsing and again when the expansion engine encounters a compile-time expression or loop. It treats a closing `>` as a delimiter in a template argument list. Inside parentheses and conditions the same token can mean greater than.

| Request | Input | Last token consumed |
| --- | --- | --- |
| 16 | Template, including attributes | Closing brace of the kernel body |
| 17 | Export, loop or conditional | Semicolon or final branch's closing brace |
| 18 | Expression in a substitution, condition or string interpolation | Final expression token |
| 19 | Loop binding and iterable | Final range or list token before the body |

Replies start with `[8, position, issue, site]`. Each complete expression has a start marker and an end marker. Operators follow their operands. The [decoder](../../../crates/laminar-runtime/src/host/parser/definitions/generics/expressions.rs) combines adjacent source ranges and checks the original token kinds. The [comparison tests](../../../crates/laminar-runtime/tests/host_generics.rs) cover the expanded kernels, locations and first diagnostic, including an associated name split across two input windows.

Through version 9, Rust classifies top-level items. Version 8 leaves evaluation and expansion to Rust. Later snapshots add [compile-time values](#evaluate-template-and-function-values-in-laminar) and [generic specialization](#specialize-generic-kernels-in-laminar). Earlier snapshots use the [Rust generic grammar](../../../crates/laminar-core/src/lang/generics.rs). A failed version 8 request stops parsing.

### Parse complete graphs in Laminar

Version 9 reads a whole graph in one request. The [graph grammar](../../../host/compiler/parser/graphs.lam) reads the name, optional dimensions and signature. It then parses local aliases and bindings in order. It requires a single final `return` and stops at the closing brace, leaving the next declaration untouched.

```lam
type Row<B, H> = Tensor<[B, H], bf16>;

#[doc("Normalize each row, then add the residual.")]
graph residual<B: dim = 1, H: dim = 128>(
    x: Row<B, H>,
    skip: Row<B, H>,
    w: weight Tensor<[H], bf16>,
) -> Row<B, H> {
    type Hidden = Row<B, H>;
    let h: Hidden = rms_norm(x, w, eps = 1e-6);
    let y = h + skip;
    return y;
}
```

Save the example as `/tmp/residual.lam` and run it with the [saved parser](#parse-module-declarations-in-laminar).

```sh
laminar check --lexer-bytecode /tmp/laminar_lexer.json --parser-bytecode /tmp/laminar_parser.json /tmp/residual.lam
```

The graph has two nodes. Both can use the module alias `Row`. The local alias `Hidden` is visible only inside `residual` after its declaration. A local alias may shadow a module alias. A second declaration of the same local alias is an error.

Request 20 starts at `graph`. The reply starts with `[9, position, issue, site]`. Each subsequent pair gives an event and a token index relative to the start of the graph. Events 72, 84 and 85 mark the name and the two braces. Events 133 and 136 mark `let` and `return`.

| Segment event | First token | Grammar reused |
| --- | --- | --- |
| 130, dimensions | `<` | Request 7 |
| 131, signature | `(` | Request 8 |
| 132, local alias | `type` | Request 3 |
| 134, bindings | First token after `let` | Request 9 |
| 135, expression | First token after `=` | Request 11 |
| 137, return values | First token after `return` | Request 10 |

Event 138 points one token past each completed segment. A syntax error can leave the last segment incomplete. The [decoder](../../../crates/laminar-runtime/src/host/parser/graph/definition.rs) checks the event boundaries and resolves types in source order, including in that last segment. This preserves the first diagnostic when an unknown type precedes a syntax error.

Rust checks outer attributes, attaches documentation, resolves aliases, type-checks the graph and plans execution. Versions 1 through 8 keep the [Rust graph parser](../../../crates/laminar-core/src/lang/parser/graph.rs) for statement order. A failed version 9 request stops parsing. The [comparison tests](../../../crates/laminar-runtime/tests/host_graph_definitions.rs) cover graph structure, alias scope and error locations.

### Select the top-level grammar in Laminar

Version 10 of the [saved parser](#parse-module-declarations-in-laminar) selects the grammar for each declaration, including in imported files. Both kernels below have angle brackets. The first declares a dimension `N` for both buffers and goes to the concrete kernel parser. In the second, `dtype` selects the template parser. The export instantiates `copy_f32`.

```lam
#[doc("Copy a row on the CPU")]
kernel copy<N: dim = 4>(act x: f32[N], out y: f32[N], param n: u32) {
    grid (1, 1, 1);
    smem 0;
    schedule { threads: 64, tile: (1, 1, 64), }
    intrinsic cpu(includes = ["cstdint"]) {
        body "for (unsigned i = 0; i < n; ++i) y[i] = x[i];";
    }
}

kernel copy_t<V: dtype>(act x: V, out y: V, param n: u32) {
    map i in 0..n { y[i] = x[i]; }
}

export copy_t<f32> as copy_f32;
```

Save this as `/tmp/copies.lam`. The command checks both `copy` and `copy_f32`.

```sh
laminar check --lexer-bytecode /tmp/laminar_lexer.json --parser-bytecode /tmp/laminar_parser.json /tmp/copies.lam
```

The [Laminar router](../../../host/compiler/parser.lam) skips balanced attributes and inspects the first keyword. It distinguishes `comptime fn` from `comptime if` using the next token. In a kernel header it recognizes `dtype`, `Codec` and `comptime` at the outer level of the parameter list. Nested angle brackets, parentheses and braces hide these markers.

Request 21 starts at the first attribute or keyword and consumes no tokens. The reply is `[10, kind, keyword, lookahead]`. The two offsets are zero-based indices relative to the start of the request. The first locates the opening keyword. The second identifies the last token examined. If that token is a synthetic EOF, the [runtime](../../../crates/laminar-runtime/src/host/parser.rs) grows the input window and retries.

| Kind | Grammar |
| --- | --- |
| 0 | Unknown item, diagnosed after checking the attributes |
| 1, 2, 3 | `mod`, `import`, `prelude` respectively |
| 4 | Type alias |
| 5 | `fn`, `uniform fn` or `comptime fn` |
| 6 | Codec |
| 7 | Generic kernel template |
| 8 | `export`, `for comptime` or `comptime if` |
| 9 | Concrete kernel |
| 10, 11 | Graph and rewrite rule respectively |

Functions, codecs, templates and exports read their own attributes. For other items, the [dispatcher](../../../crates/laminar-core/src/lang/parser/routing.rs) parses the attributes before calling the selected grammar. A failed request stops parsing. Versions 1 through 9 and callers that omit `Frontend.route` use the Rust classifier. The [routing tests](../../../crates/laminar-core/tests/parser_routing.rs) check which grammar receives the tokens. The [mixed module test](../../../crates/laminar-runtime/tests/host_generics.rs) compares source locations and first errors with Rust.

Rust still drives the module loop, resolves dependencies, registers definitions and expands exports.

### Parse concrete kernels in Laminar

Version 11 reads both `copy` and the expanded `copy_f32` in the [example above](#select-the-top-level-grammar-in-laminar). The [kernel grammar](../../../host/compiler/parser/kernels.lam) reads each header through its opening brace. It distinguishes an omitted parameter list from an empty `()`. Parameters remain in source order even when a scalar sits between two buffers.

The parser then handles one member at a time. It consumes complete `uses`, `grid`, `smem` and `intrinsic` clauses. Grid dimensions can include arithmetic and `ceil_div`. The intrinsic grammar reads backend options and the `helper` and `body` strings for CPU, CUDA, Metal and Vulkan. The strings remain opaque to Laminar.

For `map`, `reduce_rows`, `block`, structured descriptors, schedules, epilogues and tuning spaces, Laminar selects the grammar and consumes the opening keyword. Version 11 leaves their contents to Rust. Version 12 adds the [scalar grammar](#parse-scalar-kernel-bodies-in-laminar) for `map` and `reduce_rows`. Version 13 adds [epilogues and tuning](#parse-epilogues-and-tuning-constraints-in-laminar). Version 14 adds [tile and block schedules](#parse-schedules-in-laminar). Version 15 adds [structured descriptors and tile expressions](#parse-structured-descriptors-in-laminar). Version 16 adds [block statements and bindings](#parse-block-statements-and-bindings-in-laminar). Version 17 adds [block expressions](#parse-block-expressions-in-laminar). Version 18 adds [block control flow](#parse-block-control-flow-in-laminar). Version 19 adds [memory statements](#parse-block-memory-statements-in-laminar). Version 20 adds [explicit tile and matrix statements](#parse-explicit-tile-and-matrix-statements-in-laminar). Version 21 adds [tile views and shorthand](#parse-tile-views-and-shorthand-in-laminar). Version 22 adds [block helper calls and returns](#parse-block-helper-calls-and-returns-in-laminar). Version 23 adds [inline bindings](#bind-inline-helper-names-in-laminar). Version 24 adds [helper expansion plans](#plan-helper-expansion-in-laminar). Version 25 adds [function signatures and binary evaluation](#check-function-arguments-and-evaluate-constants-in-laminar). Version 26 adds [template and function value operations](#evaluate-template-and-function-values-in-laminar). Version 27 adds [generic specialization](#specialize-generic-kernels-in-laminar). Version 28 adds [interpolation and export names](#interpolate-strings-and-name-exports-in-laminar). Version 29 adds [template token expansion](#expand-template-tokens-in-laminar). Rust assembles the kernel, checks member combinations and records source locations. The [kernel callback](../../../crates/laminar-core/src/lang/parser/kernel/items.rs) applies to imported files and template expansions. Versions 1 through 10 use the Rust kernel loop with their existing fragment parsers.

| Request | Start | Result |
| --- | --- | --- |
| 22 | `kernel` | Name, optional dimensions, optional parameters and `{` |
| 23 | Member keyword or `}` | One complete clause, one structured member keyword or the closing brace |

Replies start with `[11, position, issue, site]`. Event indices are relative to the start of the request. The [decoder](../../../crates/laminar-runtime/src/host/parser/kernels.rs) reuses the declaration grammar for dimensions and parameters. Each completed list and grid axis ends with event 138 at the first token after that segment. For example, event 156 starts a grid axis, followed by its postfix expression and event 138.

The [intrinsic decoder](../../../crates/laminar-runtime/src/host/parser/kernels/intrinsic.rs) processes completed options and fields in order. An overflowing `min_sm` takes precedence over a later syntax error. An unknown option points back to its key. A missing `body` points to the backend name. A failed request stops parsing. The [kernel tests](../../../crates/laminar-runtime/tests/host_parser/kernels.rs) and [intrinsic tests](../../../crates/laminar-runtime/tests/host_intrinsics.rs) compare these diagnostics and the parsed programs with Rust.

### Parse scalar kernel bodies in Laminar

Version 12 of the [saved parser](#parse-module-declarations-in-laminar) reads the axes, bounds and statements of maps and row reductions. A third reduction axis allows a group of rows. The [Laminar grammar](../../../host/compiler/parser/scalars.lam) also reads inline helper bodies after Rust renames their parameters and locals.

```lam
fn twice(v: f32) -> f32 { v * 2.0 }

kernel affine(act x: f32, out y: f32, param n: u32) {
    map i in 0..n {
        y[i] = twice(x[i]) + 1.0;
    }
}
```

Save this example as `/tmp/affine.lam`. The formatted map shows the temporary that holds the argument to `twice`.

```sh
laminar fmt --lexer-bytecode /tmp/laminar_lexer.json --parser-bytecode /tmp/laminar_parser.json /tmp/affine.lam
```

| Request | First token | Result |
| --- | --- | --- |
| 24 | Map index | One axis and a statement block |
| 25 | First reduction index | Two or three axes and a statement block |
| 26 | Opening brace | Value helper with an explicit return or a final expression |
| 27 | Opening brace | Statement helper with an optional explicit return |

The [adapter](../../../crates/laminar-runtime/src/host/parser/scalars.rs) marks registered helper calls with tag 40. Tag 41 identifies integer zero. Tag 42 marks an integer suffix on the same line. Tags 43 and 44 mark the first token of adjacent `<<` and `>>` pairs. Each token retains its original index.

Replies start with `[12, position, issue, site]`. Each following pair identifies an event and its token index. Statements start with their kind. Expression operators follow their operands, so `a + b * c` emits multiplication first. A completed range points back to the start of its upper bound for overflow diagnostics.

A helper can share a name with a statement keyword. For example, if the module declares a function named `if`, the parser reads `if(true);` as a call. In `if(true) { ... }` the missing semicolon after the argument list sends it back to the conditional grammar. Event 36 marks the closing parenthesis of the tentative call. Its argument events remain available for diagnostics.

Rust [builds the scalar IR](../../../crates/laminar-core/src/lang/scalar_parser/events.rs), resolves builtins and codec constants, and expands helpers. A syntax error retains preceding events so that an earlier unknown builtin still wins. The [comparison tests](../../../crates/laminar-runtime/tests/host_scalars.rs) cover this ordering, helper expansion, indexing and operator precedence. Versions 1 through 11 use the Rust scalar grammar. A failed version 12 request stops parsing.

### Parse epilogues and tuning constraints in Laminar

Version 13 adds two requests to the [saved parser](#parse-module-declarations-in-laminar). Each starts at the opening brace after the keyword and consumes through its matching closing brace. The [clause grammar](../../../host/compiler/parser/clauses.lam) also runs inside imported files and expanded templates.

| Request | Clause | What Laminar parses |
| --- | --- | --- |
| 28 | `epilogue` | Ordered operations, signed `clamp` bounds and `quantize_out` encodings |
| 29 | `tune` | Parameter lists, defaults, `where` constraints and target properties |

The reply starts with `[13, position, issue, site]`. Each remaining pair gives an event and a token index. For a duplicate clamp bound the site points to the repeated name. For an omitted bound it points to `clamp`. The [epilogue adapter](../../../crates/laminar-runtime/src/host/parser/clauses.rs) resolves each encoding as it encounters it. This keeps an unknown quantization format ahead of a later missing delimiter.

Constraints use the same operator precedence as compile-time expressions. Laminar emits operators after their operands. The [tuning adapter](../../../crates/laminar-runtime/src/host/parser/clauses/tune.rs) joins adjacent operand spans and checks that each constraint covers its source. Integer conversion checks the signed 64-bit range. Rust still validates the parameter names and hardware properties and enumerates tuning candidates.

Versions 1 through 12 keep the Rust grammar for both clauses. A version 13 failure stops compilation. The [parity tests](../../../crates/laminar-runtime/tests/host_clauses.rs) compare parsed programs, signed zero and diagnostics. The [protocol tests](../../../crates/laminar-runtime/tests/host_parser/clauses.rs) check malformed replies and clause boundaries.

### Parse schedules in Laminar

Version 14 adds the [schedule grammar](../../../host/compiler/parser/schedules.lam). The position of the `schedule` member determines which request the kernel parser sends. A schedule after a `block` body describes the launch. A schedule before the body uses the tile grammar, even if a `block` follows it.

| Request | Example | What Laminar parses |
| --- | --- | --- |
| 30 | `schedule { threads: 64, tile: Tile<1, 1, 64>, bind(i, dim = thread_x); }` | Tile fields, triples, nested policies, transforms and positional or named arguments |
| 31 | `schedule { threads: 32 * 2, grid: [4, 1, 1], pdl: false }` | Launch fields, scalar and triple expression boundaries, flags and PDL triggers |

Each request starts at the opening brace. The [decoder](../../../crates/laminar-runtime/src/host/parser/schedules.rs) reads a header of `[14, position, issue, site]` followed by event and token index pairs. Successful replies consume through the closing brace. A syntax error preserves the preceding events so a bad argument or an overflowing integer still reports its original location.

The [tile reader](../../../crates/laminar-core/src/lang/parser/schedule.rs) resolves the values, checks required and duplicate fields and applies defaults. The [launch reader](../../../crates/laminar-core/src/lang/block_parser/schedule.rs) evaluates scalar fields with the module's compile-time functions. Triples and `early_stage` use unsigned constant arithmetic. Rust still performs these checks and builds the typed schedules.

Versions 1 through 13 use Rust for schedule syntax. A failed version 14 request stops compilation, including during template expansion. The [parity tests](../../../crates/laminar-runtime/tests/host_schedules.rs) compare schedules and diagnostics. The [protocol tests](../../../crates/laminar-runtime/tests/host_parser/schedules.rs) cover malformed replies and consumption boundaries.

### Parse structured descriptors in Laminar

Version 15 parses the arguments of six [structured descriptors](../../../host/compiler/parser/descriptors.lam). Each request starts just after the keyword. The kernel parser sends a separate request for a [tile epilogue](../../../host/compiler/parser/tiles.lam) after resolving the arguments of a contract, tiled GEMM or scan.

| Request | Member | Last token consumed |
| --- | --- | --- |
| 32 | `contract` with a contract name | Closing parenthesis |
| 33 | `tiled_gemm` with an optional tile triple | Closing parenthesis |
| 34 | `scan` with a scan name and optional mode arguments | Closing parenthesis |
| 35 | `attention_desc` | Required semicolon |
| 36 | `utility_desc` | Required semicolon |
| 37 | `moe_desc` | Required semicolon |
| 38 | `;`, `{}` or `{ epilogue { relu(acc + 1) } }` | Semicolon or outer closing brace |

Replies start with `[15, position, issue, site]` followed by pairs of event tags and token indices. The [descriptor decoder](../../../crates/laminar-runtime/src/host/parser/descriptors.rs) checks event order and fragment boundaries. Rust resolves the descriptor kind, validates field names and encodings, checks required fields and applies defaults. On a syntax error the parser returns the events it has already recognized. This lets a bad integer or encoding take precedence over a later missing delimiter.

Tile expressions use postfix order for arithmetic, nested calls, index expressions and conditions. The [tile decoder](../../../crates/laminar-runtime/src/host/parser/tiles.rs) checks that each successful reduction covers a contiguous token range. Parentheses affect the range and disappear before [typed resolution](../../../crates/laminar-core/src/lang/parser/tile_expr/events.rs). Rust resolves intrinsic names, buffer references and scalar parameters.

Versions 1 through 14 use Rust for these grammars. The [parity tests](../../../crates/laminar-runtime/tests/host_descriptors.rs) compare typed kernels, template expansions and diagnostics. The [protocol tests](../../../crates/laminar-runtime/tests/host_parser/descriptors.rs) reject malformed replies. The [bootstrap script](../../../scripts/bootstrap.sh) compares the CPU source emitted by two rebuilt frontends for a generic GEMM with a tile epilogue.

### Parse block statements and bindings in Laminar

Version 16 selects the grammar at the start of each [block statement](../../../host/compiler/parser/blocks.lam). It distinguishes outer kernel statements, nested uniform statements and lane statements. For example, a lane can write to a shared buffer. A barrier inside that lane would require participation from threads that might never reach it.

```lam
kernel exchange(act x: f32, out y: f32) {
    block {
        shared data: [f32; 32];
        let i: u32 = tid_x();
        data[i] = x[i];
        sync(cta, shared);
        y[i] = data[31u - i];
    }
    schedule { threads: 32; }
}
```

| Request | Input | Result |
| --- | --- | --- |
| 39 | Statement in the outer kernel block | Statement selection, including shared allocations |
| 40 | Nested uniform statement | Statement selection in a uniform scope |
| 41 | Lane statement | Statement selection with lane control flow and diagnostics for forbidden collective operations |
| 42 | `let` header | Name, optional `mut`, type shape and the position of `=` |
| 43 | `local` array | Name, element type, length expression and semicolon |
| 44 | `shared` allocation | Array with alignment, offset and initializer options, or the prefix through `SharedTile` |

The [runtime](../../../crates/laminar-runtime/src/host/parser/blocks.rs) reads `[16, position, issue, site]` followed by pairs of event tags and token indices. For a statement selection, position 1 identifies the leading token. The typed reader starts at that same token. For `sync`, `pdl_wait`, `pdl_trigger`, `async_commit`, `async_wait` and `comment`, Laminar parses the entire call through the semicolon. The runtime checks the argument positions before advancing. An invalid scope or arithmetic error in an earlier argument takes precedence over later punctuation.

The [binding grammar](../../../host/compiler/parser/bindings.lam) identifies scalar, vector, array and fragment annotations. The [typed reader](../../../crates/laminar-core/src/lang/block_parser/bindings.rs) resolves names and types, evaluates lengths and computes shared memory offsets. At version 16 Rust parses the expressions within these statements. Rust also expands registered helpers, manages nested scopes and constructs BlockIR.

Versions 1 through 15 retain Rust statement selection and binding syntax. The [parity tests](../../../crates/laminar-runtime/tests/host_blocks.rs) include inlined functions and generic exports. Protocol tests cover [statement boundaries](../../../crates/laminar-runtime/tests/host_parser/blocks.rs) and [declaration errors](../../../crates/laminar-runtime/tests/host_parser/bindings.rs).

### Parse block expressions in Laminar

Version 17 adds request 45 for one [block expression](../../../host/compiler/parser/block_exprs.lam). The parser stops before the enclosing delimiter. A pair of dots starts a loop range. A single dot selects a vector lane. The [adapter](../../../crates/laminar-runtime/src/host/parser/block_exprs.rs) marks adjacent shift operators and same-line numeric suffixes before sending tokens. This preserves the distinction between `n >> 2` and `n > > 2`.

```lam
kernel scale(act x: f32, out y: f32) {
    block {
        let i: u32 = tid_x();
        y[i] = max(x[i] * 2.0 + f32((i & 7u) << 1u), 0.0);
    }
    schedule { threads: 32; }
}
```

The grammar shares nine precedence levels with scalar expressions. It selects the operands of unary and binary operators, casts, indexing, vector extraction, calls and `if` expressions. It recognizes target and dtype comparisons and qualified codec members. The [generic call grammar](../../../host/compiler/parser/block_calls.lam) handles `load`, `vec_load`, `vec_extract` and `quant_read`, including their nested expressions and options.

The reply starts with `[17, position, issue, site]` and continues with event and token index pairs. Each nested expression has a begin event and an exclusive end. Operators follow their operands. For example, `x[i] + 2 * 3` emits the buffer read, the two literals, multiplication and finally addition. The [typed reader](../../../crates/laminar-core/src/lang/block_parser/exprs/events.rs) checks contiguous operand ranges and reduces the events in the supplied order. A syntax failure keeps the event prefix so earlier lookup, conversion and arity errors can surface first.

Versions 1 through 16 use the Rust expression grammar. Rust still resolves types and intrinsic semantics, checks generic argument values, expands calls and builds BlockIR. The [core tests](../../../crates/laminar-core/tests/parser_block_expressions.rs) change the event order to verify that it controls the tree. The [parity tests](../../../crates/laminar-runtime/tests/host_block_exprs.rs) compare typed bodies and diagnostics. The [protocol tests](../../../crates/laminar-runtime/tests/host_parser/block_exprs.rs) exercise source boundaries and malformed replies.

### Parse block control flow in Laminar

Version 18 parses [loop headers, guards and branch continuations](../../../host/compiler/parser/block_flow.lam). A header ends at the opening brace. This lets the [typed reader](../../../crates/laminar-core/src/lang/block_parser/flow.rs) install the loop variable before resolving the body. Uniform guards can also end with a complete early return. Attaching an `else` to an early return reports the error at `return`.

```lam
kernel double_values(act x: f32, out y: f32, param n: u32) {
    grid (ceil_div(n, 32), 1, 1);
    block {
        let i: u32 = bid_x() * 32u + tid_x();
        lane_if i < n {
            let mut sum: f32 = 0.0;
            for k: u32 in 0u..4u step 2u {
                sum = sum + x[i];
            }
            y[i] = sum;
        }
    }
    schedule { threads: 32; }
}
```

| Request | Input starts at | Result |
| --- | --- | --- |
| 46 | Induction variable after `for_uniform`, `lane_for` or a lane `for` | Variable, optional type, bounds, optional `step` or `shr`, optional `unroll` and brace |
| 47 | Variable after `comptime_for` or `comptime for` | Variable, bounds and brace |
| 48–50 | Condition in a uniform, lane or compile-time branch | Expression and brace, or a uniform early return |
| 51–53 | `else` in the same three contexts | Brace or the keywords introducing the next condition |

The [adapter](../../../crates/laminar-runtime/src/host/parser/block_flow.rs) reads `[18, position, issue, site]` followed by event and token index pairs. Tags 31 through 40 mark control flow. Bounds, conditions and additive steps embed version 17 postfix events. The adapter converts their offsets to expression-relative indices. This preserves the original source locations and avoids a second parser invocation for each expression.

Versions 1 through 17 retain the Rust control-flow grammar. Rust still manages scopes, evaluates constant shifts and unroll factors, checks types and constructs BlockIR. The [parity tests](../../../crates/laminar-runtime/tests/host_block_flow.rs) compare expanded bodies and first errors. The [protocol tests](../../../crates/laminar-runtime/tests/host_parser/block_flow.rs) and [typed reader tests](../../../crates/laminar-core/tests/parser_block_flow.rs) exercise malformed replies.

### Parse block memory statements in Laminar

Version 19 of the [saved parser](../../../host/compiler/parser/block_memory.lam) reads six forms through their terminating semicolons. Each expression uses the same postfix encoding as a loop bound. The [adapter](../../../crates/laminar-runtime/src/host/parser/block_memory.rs) checks the statement kind and converts expression offsets before handing events to the [typed reader](../../../crates/laminar-core/src/lang/block_parser/memory.rs).

| Request | Form | Operands |
| --- | --- | --- |
| 54 | `i = i + 1u;` | Name and value |
| 55 | `y[i] = x[i];` | Buffer, index and value |
| 56 | `atomic_add(global, y[i], 1u) -> old;` | Memory space, buffer, index, value and optional result name |
| 57 | `store<u32>(shared, s, i, x[i], scope=disjoint);` | Element type, memory space, buffer, index, value and options |
| 58 | `vec_store<u32x4>(y, i, v);` | Vector type, buffer, index, vector and options |
| 59 | `async_copy(s[i], x[i], 4);` | Shared destination, global source, byte count and options |

This kernel reverses 32 groups of four words. Each thread copies 16 bytes. The indices count elements. The wait drains pending transfers and the barrier makes every group's writes visible to its peers.

```lam
kernel reverse_groups(act x: u32, out y: u32) {
    block {
        shared tile: [u32; 128] align 16;
        let i = tid_x();
        async_copy(tile[4u * i], x[4u * i], 16, align=static(16));
        async_commit();
        async_wait(0);
        sync(cta, shared);
        let v = vec_load<u32x4>(tile, 4u * (31u - i));
        vec_store<u32x4>(y, 4u * i, v);
    }
    schedule { threads: 32; }
}
```

The reply starts with `[19, position, issue, site]`. Tags 31 through 38 mark the head, type, space, buffer, byte count, option key, result name and semicolon. A failed reply retains the preceding events. An indexed store resolves its target before the index. An atomic addition resolves the target after its optional result and semicolon. The [parity tests](../../../crates/laminar-runtime/tests/host_block_memory.rs) check both error orders. The [protocol tests](../../../crates/laminar-runtime/tests/host_parser/block_memory.rs) check offsets and malformed replies.

Versions 1 through 18 retain Rust memory statement parsing. Rust still resolves buffers, evaluates alignment and byte counts, infers access scopes and constructs BlockIR. Pass 3 checks 4-, 8- and 16-byte transfer widths and alignment of both element offsets. The [Keel](../../../crates/laminar-runtime/tests/keel_block_memory.rs) and [CPU C++](../../../crates/laminar-core/tests/block_cpu_launch.rs) paths implement copies synchronously.

### Parse explicit tile and matrix statements in Laminar

Version 20 of the [saved parser](../../../host/compiler/parser/block_tiles.lam) reads explicit tile operations. The following block computes an 8 by 8 matrix product.

```lam
kernel tile_product(act x: f32, weight w: f32, out y: f32) {
    block {
        shared a: [f32; 64];
        shared b: [f32; 64];
        copy_tile<f32, 8, 8>(global, x, 0, 8, shared, a, 0, 8);
        copy_tile<f32, 8, 8>(global, w, 0, 8, shared, b, 0, 8);
        sync(cta, shared);
        frag_zero acc: frag<f32, 8, 8>;
        mma_accum<8, 8, 8>(acc, a, 0, 8, b, 0, 8, false);
        frag_store<f32, 8, 8>(acc, global, y, 0, 8);
    }
    schedule { threads: 32; }
}
```

| Request | Form |
| --- | --- |
| 60 | `copy_tile` with memory spaces, offsets, strides and optional limits, alignment or swizzle |
| 61 | `frag_zero` with an accumulator name, element type and dimensions |
| 62 | `mma_accum` with optional operand types and swizzles |
| 63 | `frag_store` with optional limits and a guarded fallback |
| 64 | Short or full `mma_tile`, including any clauses before its first body |
| 65 | Further `mma_tile` clauses after a scoped body |

The [adapter](../../../crates/laminar-runtime/src/host/parser/block_tiles.rs) checks the reply header `[20, position, issue, site]`. Tags 31 through 42 mark the head, identifier, dimension, boolean, option key, `label`, `direct_dst`, `dynamic`, `fast`, `guard`, opening brace and semicolon. Offsets, strides, limits and guards use the block expression encoding.

A successful fragment ends immediately after a semicolon or opening brace. The [typed reader](../../../crates/laminar-core/src/lang/block_parser/tiles.rs) resolves earlier operands before reporting a later syntax error. It parses a scoped body with its own bindings and restores the enclosing scope before requesting another clause. A trailing semicolon after a body is optional. The [parity tests](../../../crates/laminar-runtime/tests/host_block_tiles.rs) compare the resulting trees and first diagnostics with Rust.

Versions 1 through 19 use Rust for these operations. Rust still evaluates constants, resolves buffers and constructs BlockIR.

### Parse tile views and shorthand in Laminar

Version 21 of the [saved parser](../../../host/compiler/parser/block_views.lam) reads the shorthand in the [8 by 8 matrix product](../../../examples/tile_product.lam). Its two source views show named and positional arguments. The first copy takes its shape from the shared tile. The second copy supplies matching dimensions explicitly. The multiplication sets `b_transposed = false` because a square tile also matches the transposed layout.

| Request | Start of fragment | What it parses |
| --- | --- | --- |
| 66 | `SharedTile` | Element type, dimensions, swizzle, alignment and byte offset |
| 67 | `TileView` | Constructor, buffer, extents, optional stride and base offset |
| 68 | `copy_tile(` | Both directions between a shared tile and a subtile, including stage count, alignment and label |
| 69 | `mma_accum(` | Accumulator, shared operands, optional transposition and label |
| 70 | `frag_store(` | Fragment, destination subtile and optional label |
| 71 | `frag_zero()` | Initializer after the fragment binding |

All six requests include the final semicolon. The [adapter](../../../crates/laminar-runtime/src/host/parser/block_views.rs) checks the reply header `[21, position, issue, site]`. Tags 31 through 38 mark the head, identifier, compile-time value, option key, subtile view name, alignment, byte offset and semicolon. View arguments and subtile offsets carry block expression trees. A failed request retains the earlier operands so an invalid buffer or type takes priority over a later syntax error.

The [typed reader](../../../crates/laminar-core/src/lang/block_parser/tile_sugar.rs) still evaluates compile-time values, checks memory spaces and dimensions, derives bounds and constructs BlockIR in Rust. Views follow lexical scope. A copy from a shared tile to a view requires explicit subtile dimensions. A fragment store can infer them from its accumulator. Versions 1 through 20 retain the Rust shorthand parser.

The [bootstrap script](../../../scripts/bootstrap.sh) compares the example’s Keel IR across stages two and three. It expands the shorthand with `laminar fmt`, recompiles the explicit operations and checks that the IR is identical. The [runtime tests](../../../crates/laminar-runtime/tests/host_block_views.rs) exercise clipped writes and zero-filled reads with strided views.

### Parse block helper calls and returns in Laminar

Version 22 of the [saved parser](../../../host/compiler/parser/block_helpers.lam) distinguishes calls used as statements, explicit returns and trailing values in plain and uniform functions. Consider a helper that returns a local value.

```lam
fn lift(x: f32) -> f32 {
    let t = x * 2.0;
    t + 1.0
}
```

For `let y = lift(x);`, the existing block expression parser reads the call. The [typed reader](../../../crates/laminar-core/src/lang/block_parser/v2_inline.rs) finds the function, checks whether it can run in the current region and renames its parameters and locals. It asks the saved parser about one body item at a time. The first reply delegates the binding to the statement parser. The second supplies the expression for the result. The type of the renamed `t` remains available while inferring the type of `y`.

| Request | Input | Result |
| --- | --- | --- |
| 72 | Registered statement call, including `Codec::method(...)` | Name, optional member, parentheses, argument expressions and optional semicolon |
| 73 | Body item in a value call | Statement lookahead, explicit return or trailing expression through the closing brace |
| 74 | Body item in a statement call | Statement lookahead or explicit return |

The [runtime adapter](../../../crates/laminar-runtime/src/host/parser/block_helpers.rs) checks the header `[22, position, issue, site]` and marker offsets. Tags 31 through 38 identify the name, member, opening parenthesis, closing parenthesis, semicolon, return keyword, closing brace and statement decision. Arguments and result values use the [block expression events](#parse-block-expressions-in-laminar). A statement decision reports the number of tokens examined so the runtime can grow a truncated window. The caller leaves its cursor at the start of that statement.

A call without a semicolon still resolves its arguments before the reader restores the cursor. This preserves an earlier operand error. In version 22, Rust retains name lookup, legality checks, hygienic expansion, type inference and BlockIR construction. Versions 1 through 21 use the Rust helper grammar. The [wire tests](../../../crates/laminar-runtime/tests/host_parser/block_helpers.rs) reject malformed replies. The [parity tests](../../../crates/laminar-runtime/tests/host_block_helpers.rs) compare the expanded bodies and first diagnostics with Rust and run a nested codec call through Keel.

### Bind inline helper names in Laminar

Version 23 uses the [Laminar name resolver](../../../host/compiler/parser/inline.lam) for scalar and block helpers, including codec methods. Each call gets a distinct expansion number. A by-value parameter refers to the temporary holding its argument. A reference parameter refers to the caller’s binding.

Consider the body `{ let y = x; y }` with a single parameter `x`. The [runtime](../../../crates/laminar-runtime/src/host/parser/inline.rs) sends request 75, then the sorted, unique parameter names as identifier tokens, the original body including braces and one EOF. The resolver sees the following positions.

| Token index | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Input | `x` | `{` | `let` | `y` | `=` | `x` | `;` | `y` | `}` |

The result is `[23, 1, 8, 3, 3, 5, 0, 7, 3]`. The header gives the version, parameter count and body length without EOF. The remaining pairs connect each use to a binding. The declaration at 3 binds itself and the use at 7. The use at 5 binds to parameter 0. The [typed reader](../../../crates/laminar-core/src/lang/v2/inline.rs) checks the original spellings before applying substitutions. Token spans stay attached to the original source.

The resolver collects bindings before looking up uses. It compares full spellings when names share a table slot. A formal parameter takes precedence over a local of the same name. As in the reference compiler, all locals of one spelling in a helper share a generated name. The typed readers enforce lexical scopes. A member after `.` or `::` and an option key inside parentheses retain their spellings. A bound after `..` is a variable use, so `0..limit` refers to the helper’s argument even if the caller also declares `limit`.

Versions 1 through 22 use the independent Rust resolver. In version 23, Rust chooses the callee, validates arguments, constructs temporaries, applies the edits and assembles the expanded statements. The [protocol tests](../../../crates/laminar-runtime/tests/host_parser/inline.rs) cover binding positions and malformed replies. The [execution tests](../../../crates/laminar-runtime/tests/host_inline.rs) check repeated expansion, nested references, diagnostic locations and Keel results.

### Plan helper expansion in Laminar

Version 24 uses the [Laminar planner](../../../host/compiler/parser/inline_plan.lam) to decide how a helper runs and how each argument enters the body. For example, consider this call with `t` initially equal to 3.

```lam
fn update(dst: &mut f32, delta: f32) {
    dst = dst * 2.0;
    dst = dst + delta;
}
```

The call `update(t, t + 1.0);` aliases `dst` to `t` and evaluates `delta` once into a temporary before the body starts. The first assignment sets `t` to 6. The second adds 4, giving 10.

For a potential statement call, the planner first checks whether the caller can invoke the helper. This ensures an illegal collective call is diagnosed before any malformed argument. A full request follows once the typed reader resolves the operands and sees the semicolon. Value calls need only the full request. A compile-time call that evaluates to a constant needs no runtime expansion.

The [adapter](../../../crates/laminar-runtime/src/host/parser/inline_plan.rs) sends `[255, 76, caller, kind, usage, returns_value, depth]` followed by two zero-terminated lists. The first describes formal parameters in declaration order. The second describes argument expressions. The second list is empty during statement lookahead.

| Field | Values |
| --- | --- |
| Caller or body region | 1 scalar, 2 uniform block, 3 lane |
| Callee kind | 1 plain, 2 uniform, 3 compile-time |
| Usage | 0 statement lookahead, 1 statement, 2 value |
| Declared result | 0 absent, 1 present |
| Formal | 1 scalar, 2 mutable scalar, 3 buffer reference, 4 fragment reference |
| Argument | 1 expression, 2 variable |

A reply begins with `[24, issue, site, region]`. A successful full plan has one action per argument. Action 1 creates a temporary. Action 2 forwards the original variable. Statement lookahead and errors return region zero without actions. Issue codes in priority order are 1 for an illegal uniform call, 2 for a missing return type, 3 for reaching the nesting limit of 16, 4 for an argument count mismatch and 5 for an invalid reference. Only issue 5 uses the site field, which holds the zero-based index of the first invalid argument.

The [typed readers](../../../crates/laminar-core/src/lang/v2/plan.rs) resolve callees, retain source spans, check plan invariants and construct the scalar or block IR. Parsers through version 23 use the independent Rust planner. The [protocol tests](../../../crates/laminar-runtime/tests/host_parser/inline_plan.rs) check malformed requests and replies. The [execution tests](../../../crates/laminar-runtime/tests/host_inline_plan.rs) check diagnostics, expansion order and the resulting values through Keel.

### Check function arguments and evaluate constants in Laminar

Version 25 adds two requests to the [saved frontend](../../../crates/laminar-runtime/src/host/parser/values.rs). Both work on resolved values. Earlier snapshots keep the Rust implementations.

Consider a kernel that accepts `comptime Bias: fn(u32) -> f32` and uses `capacity(N)` to size a shared buffer.

```lam
fn exchange_bias(i: u32) -> f32 { let v = f32(i & 3u); v * 2.0 }
comptime fn capacity(n: u32) -> u32 { (n + 7u) / 8u * 8u }
```

The [signature checker](../../../host/compiler/parser/signatures.lam) accepts `exchange_bias`. For a user definition it checks uniformity, argument count, the first mismatched parameter and the return type in that order. Canonical labels include reference mutability, address spaces and fragment dimensions. Only an unresolved name can match a scalar builtin. Each builtin requires its exact arity and `f32` for every parameter and the result.

Request 77 starts with `[255, 77, kind, expected_uniform]`. Kind 0 means unresolved, 1 inline, 2 uniform and 3 compile-time. A zero-terminated name precedes the expected signature and then the actual signature. Each signature contains a return label followed by parameter labels, all zero-terminated. An empty return label means void. An empty parameter label ends the list. The reply is `[25, issue, site]`. Issue 0 accepts the argument. Issues 1 through 4 follow the check order above. Issue 5 reports an unknown name or mismatched builtin. Only issue 3 uses the zero-based parameter index.

For `capacity(33)` the [binary evaluator](../../../host/compiler/parser/constant.lam) computes 40, then 5, then 40. It represents signed 64-bit integers as eight little-endian bytes. Arithmetic wraps to 64 bits. Division truncates toward zero. Dividing the minimum integer by −1 wraps to the minimum integer with zero remainder. Shift counts must fit `u32` and use their low six bits. Equality compares value tags and contents. String addition preserves embedded zero bytes.

Request 78 starts with `[255, 78, operator, left_kind, right_kind]`. Four little-endian bytes give the left payload length. The two payloads follow. Operator codes follow `ConstantOp` in the [parser entry](../../../host/compiler/parser.lam). Kinds 1 through 7 identify integers, booleans, strings, dtypes, codecs, function references and identifiers. A boolean occupies one byte. Text uses UTF-8. The reply starts with `[25, issue, kind]`. Success has issue 0 followed by a value kind and one word per byte. Issues 1 through 4 report division by zero, remainder by zero, invalid shifts and incompatible operands. Errors have kind 0 and no payload.

The [signature tests](../../../crates/laminar-runtime/tests/host_signatures.rs) and [constant tests](../../../crates/laminar-runtime/tests/host_constants.rs) exercise the saved passes directly and through exported kernels.

### Evaluate template and function values in Laminar

Version 26 adds a [value evaluator](../../../host/compiler/parser/values.lam) for compile-time functions and generic templates. In this example the template compares the identifier `f32` with the dtype `f32`. The spellings match, so the evaluator skips the division by zero and exports `copy4`.

```lam
comptime fn width(n: i32) -> i32 { max(-n, i32(!false)) }
kernel copy<comptime N: i64>(act x: f32, out y: f32, param n: u32) {
    map i in 0..n { y[i] = x[i]; }
}
comptime if ident("f32") == f32 || 1 / 0 == 0 {
    export copy<width(-4)> as copy4;
}
```

The function `width(-4)` computes `max(4, 1)`. The evaluator checks each argument and return at the declared type. It checks the signed and unsigned 32-bit ranges. The other supported integer annotations preserve the 64-bit payload, including the narrow types. Casts to `i32`, `u32`, `i64` and `u64` preserve integers and convert booleans to zero or one. A name outside the builtin set continues to user function lookup.

Template addition, subtraction, multiplication, division, remainder and ordered comparisons reuse request 78. Template equality compares identifiers, dtypes, codec names and function references by spelling across those four tags. Strings remain distinct. Equality inside `comptime fn` keeps its tag check.

The [adapter](../../../crates/laminar-runtime/src/host/parser/values.rs) sends `[255, 79, operation, count]` followed by a zero-terminated name. Only conversions and builtins take a name. Each operand starts with its kind and four little-endian bytes giving the payload length. Kinds and contents follow request 78. Builtin calls with more than two arguments use count 3 and omit operands. The caller retains the actual count for diagnostics.

| Operation | Input | Result |
|---|---|---|
| 0, 1 | Integer or boolean | Arithmetic negation or logical inversion |
| 2 | Type name and one value | Checked value with its destination tag |
| 3 | Callee name and arguments | Integer cast, minimum, maximum or user lookup |
| 4 | Text or symbol | Validated identifier |
| 5, 6 | Two template values | Equality or inequality |
| 7, 8 | Left boolean of `&&` or `||` | Final boolean or a request to evaluate the right operand |

Replies start with `[26, issue, kind]`. Issue 0 returns a value with one word per byte. Other issues have kind 0 and no payload. Issues 1 and 2 report incompatible types and range failures. Issue 3 continues to user lookup. Issues 4 through 7 report wrong argument counts or types for casts and extrema. Issue 8 reports an invalid identifier. Issue 9 requests the right operand.

Rust still walks expressions, resolves names, manages scopes and evaluation limits, and attaches diagnostics to source spans. Earlier snapshots use the [Rust value evaluator](../../../crates/laminar-core/src/lang/v2/values.rs) for these operations. The [value tests](../../../crates/laminar-runtime/tests/host_values.rs) compare evaluation order, results and diagnostics. The [protocol tests](../../../crates/laminar-runtime/tests/host_parser/values.rs) check malformed requests and replies.

### Specialize generic kernels in Laminar

Version 27 uses the [Laminar planner](../../../host/compiler/parser/specialize.lam) for generic argument binding and compile-time iteration. The outer loop in this example creates two kernels. The first adds 1 to every element. The second adds 1, then 2, then 3.

```lam
kernel offset<comptime K: u32, comptime Stop: u32 = K + 1>(
    act x: f32, out y: f32, param n: u32
) {
    map i in 0..n {
        let mut v = x[i];
        comptime for j in 1..Stop { v = v + f32(j); }
        y[i] = v;
    }
}
for comptime (count, label) in [(1, "plus1"), (3, "plus6")] {
    export offset<count> as label;
}
```

Save the example as `/tmp/offset.lam`. Use the [saved lexer and parser](#parse-module-declarations-in-laminar) to inspect the generated code and its source locations.

```sh
laminar expand /tmp/offset.lam --kernel plus6 --lexer-bytecode /tmp/laminar_lexer.json --parser-bytecode /tmp/laminar_parser.json
laminar symbols --path /tmp/offset.lam --templates --json --lexer-bytecode /tmp/laminar_lexer.json --parser-bytecode /tmp/laminar_parser.json
```

`expand` follows imports before filtering kernels. `symbols` indexes each selected file separately. Both commands stop on a saved frontend error.

The caller supplies `count` from the outer loop. The default for `Stop` sees the bound value of `K`. The planner selects supplied, default or missing for each parameter in declaration order. Too many arguments fail before evaluating any expression. A missing argument fails when evaluation reaches that parameter. This preserves an earlier error in a supplied argument or default.

The planner checks dtype, codec, `u32`, `i64`, boolean, string, identifier and function parameters. A conversion can change the tag while retaining the payload. The [typed reader](../../../crates/laminar-core/src/lang/generics/plan.rs) evaluates expressions in the selected scope, resolves codecs and checks function signatures. Rust still manages the environment, applies [token expansion plans](#expand-template-tokens-in-laminar), records symbol provenance and builds kernel IR.

A tuple binding requires a list of tuples. The planner reports how many leading rows match the binding width. Their expressions run before a later width error is reported. A scalar binding accepts lists and integer ranges. Descending ranges are empty. Template ranges allow up to 4,096 iterations.

A `comptime fn` requests at most 64 integers at a time. This lets the [function evaluator](../../../crates/laminar-core/src/lang/v2/eval_comptime.rs) honor early returns and its evaluation budget without allocating the whole range. An inclusive range ending at `i64::MAX` includes that value even when the final batch is full. The evaluator restores a shadowed loop variable after the loop.

The [adapter](../../../crates/laminar-runtime/src/host/parser/specialize.rs) sends `[255, 80, operation]` followed by the fields below. Counts and widths use four little-endian bytes. A range bound uses eight little-endian bytes. A flag occupies one byte. Replies start with `[27, result]`.

| Operation | Input | Result and payload |
|---|---|---|
| 0 | Supplied count and a default flag per parameter | 0 with a source per parameter (1 supplied, 2 default, 3 missing) or 1 for too many |
| 1 | Parameter kind, value kind and raw payload | 2 with the destination tag, 3 for incompatible types or 4 for overflow |
| 2 | Tuple flag, domain (0 range, 1 list, 2 tuple list), binding width, row count and tuple widths | 5 for a binding mismatch, 6 to evaluate bounds or 7 with the valid row count |
| 3 | Function flag, inclusive flag, start and end | 8 with eight byte words per integer or 9 for an excessive template range |

The [specialization tests](../../../crates/laminar-runtime/tests/host_specialize.rs) compare modules, source locations and errors with Rust and execute generated kernels on Keel. The [protocol tests](../../../crates/laminar-runtime/tests/host_parser/specialize.rs) reject mismatched sources, invalid tuple boundaries and truncated or reordered ranges. Versions through 26 keep the independent Rust planner.

### Interpolate strings and name exports in Laminar

Version 28 uses [Laminar](../../../host/compiler/parser/text.lam) to scan interpolation boundaries, format compile-time values and construct export names. Earlier snapshots use the [Rust reference](../../../crates/laminar-core/src/lang/generics/text.rs).

```lam
#[doc("{{offset}} = {N}")]
kernel offset<comptime N: u32>(act x: f32, out y: f32, param n: u32) {
    map i in 0..n { y[i] = x[i] + f32(N); }
}
export offset<3>;
for comptime N in [7, 11] {
    export offset<N + 1> as "apply_{N * 2}";
}
```

The default export is `offset_3`. In the loop, the supplied argument reads the outer `N`. The name and documentation see the bound parameter, so the first iteration yields `apply_16` with documentation `{offset} = 8`. The second yields `apply_24`. Use `laminar symbols --templates --json` to inspect the bound arguments.

Doubled braces produce a literal brace. Nested braces in an expression count toward its depth. The scanner retains completed expressions before an unmatched or unterminated brace. Rust evaluates those expressions in order through the selected frontend. An earlier division by zero therefore takes priority over a later unmatched brace.

The [runtime](../../../crates/laminar-runtime/src/host/parser/text.rs) sends `[255, 81, operation]`. Each tagged value has a kind, a four-byte little-endian payload length and the payload bytes. Signed integers use eight little-endian bytes. The formatter handles the full signed range, including `i64::MIN`.

| Operation | Input | Result |
|---|---|---|
| 0 | Decoded UTF-8 string | Ordered literal, escape, expression and error records |
| 1 | One tagged value | Text for an expression or a bound argument |
| 2 | Tagged template string and each argument | Default name with an underscore before each argument |
| 3 | One tagged alias | Explicit name or incompatible type |

A scan reply begins with `[28, 0]`. Each triple is `[kind, start, end]` with a half-open byte range relative to the string. Kind 0 is plain text. Kind 1 covers both bytes of an escape. Kind 2 excludes the enclosing braces of an expression. Kinds 3 and 4 mark a lone closing brace and an unfinished expression respectively.

Other replies begin with `[28, result]`. Result 1 carries text, and result 2 carries the rejected name, each with one word per UTF-8 byte. Result 3 rejects integer and boolean aliases. Names start with an ASCII letter or underscore and may include digits after the first character. Rust checks the ranges and identifiers before building kernel IR.

The [frontend tests](../../../crates/laminar-runtime/tests/host_text.rs) compare source locations, documentation, bound arguments and diagnostic order with Rust. They also execute the generated exports through Keel. The [protocol tests](../../../crates/laminar-runtime/tests/host_parser/text.rs) cover malformed payloads and invalid UTF-8 boundaries.

### Expand template tokens in Laminar

Version 29 adds a [token expansion planner](../../../host/compiler/parser/expand.lam). It classifies each token in a template attribute, parameter list or body. It selects the binding to substitute and emits concrete tokens for its value. It also decides which conditional arms to expand immediately and which to preserve for the target.

```lam
kernel shift<comptime N: u32>(act x: f32, out y: f32) {
    block {
        let i = tid_x();
        lane_if i < 32u {
            let mut v = x[i];
            comptime for N in [1, 2] {
                comptime if N == 1 {
                    v = v + f32(N);
                } else {
                    v = v + f32(comptime(N * 2));
                }
            }
            let ident("tmp_{N}") = v + f32(N);
            y[i] = ident("tmp_{N}");
        }
    }
    schedule { threads: 32; }
}
export shift<3> as plus8;
```

The loop shadows the template parameter and adds 1 and 4. After the loop the parameter is 3 again, so the final binding is `tmp_3`. The resulting kernel adds 8 to each input. Save the example as `/tmp/shift.lam` and inspect it with the [rebuilt frontend](#parse-module-declarations-in-laminar).

```sh
laminar expand /tmp/shift.lam --kernel plus8 --lexer-bytecode /tmp/laminar_lexer.json --parser-bytecode /tmp/laminar_parser.json
```

The [runtime](../../../crates/laminar-runtime/src/host/parser/expand.rs) sends `[255, 82, operation]`. Replies start with `[29, operation]`.

| Operation | Request payload | Reply payload |
|---|---|---|
| 0 | Four-byte little-endian binding count, sorted binding names as identifier tokens, source tokens and EOF | One action and slot pair per source token, excluding EOF |
| 1 | A tagged compile-time value | Token kind followed by one word per payload byte |
| 2 | Two flags for a selected arm and a deferred predicate, followed by the current test | Skip, inline, emit an else, start a deferred conditional or append a deferred condition |

A scan marks copies, bindings, string interpolations, conditionals, loops, `comptime(...)`, `ident(...)` and codec paths. Binding slots start at one. Zero means no binding. A codec path carries a fallback slot for a name that does not resolve to a codec. A negative integer emits a minus token and an unsigned magnitude, including at `i64::MIN`.

The [expansion driver](../../../crates/laminar-core/src/lang/generics/expand.rs) applies the plan in source order. It enters a new scope for each loop row. Once a branch is selected, the driver still parses later conditions but skips their evaluation. An unresolved target predicate keeps a braced branch for later lowering. The driver supplies an end marker when parsing a slice so a substitution at the end of a codec argument consumes its closing parenthesis exactly once.

Version 30 also [finds the template parts and resolves codecs](#assemble-templates-and-resolve-codecs-in-laminar). Rust supplies scopes and attaches source spans. Earlier snapshots use the Rust expansion planner. The [differential tests](../../../crates/laminar-runtime/tests/host_expansion.rs) compare tokens, target branches, diagnostics and native results. The [protocol tests](../../../crates/laminar-runtime/tests/host_parser/expand.rs) cover binding collisions, malformed replies and all conditional states.

### Assemble templates and resolve codecs in Laminar

Version 30 adds an [assembly planner](../../../host/compiler/parser/assemble.lam). It finds the attributes, header, parameter list and body of a template. It splits the parameter list and resolves each `Codec` parameter. It also resolves `W::method(...)` calls and constants such as `W::group_size`.

```lam
codec Scaled {
    storage: f32,
    group_size: 4,
    companions: (weight scale: f32,),
    fn read(w: &global<f32>, scale: &global<f32>, i: u32) -> f32 { w[i] * scale[i] }
}
kernel unpack<W: Codec>(weight w: W, out y: f32) {
    block {
        let i = tid_x();
        lane_if i < 32u { y[i] = W::read(w, i); }
    }
    schedule { threads: 32; }
}
export unpack<Scaled> as unpack_scaled;
```

The exported kernel takes `weight w: f32` and `weight w_scale: f32`. The call becomes `Scaled::read(w, w_scale, i)`. Laminar adds the companions only when the first argument is a parameter with the same codec and the method expects exactly that many more arguments. Save the example as `/tmp/unpack.lam` and expand it with the built-in frontend.

```sh
laminar expand /tmp/unpack.lam --frontend laminar
```

The [runtime](../../../crates/laminar-runtime/src/host/parser/assemble.rs) sends `[255, 83, operation]`. Replies start with `[30, operation]`. Positions count tokens from the start of the slice.

| Operation | Request payload | Reply payload |
|---|---|---|
| 0 | A flag for replacement documentation, template tokens and EOF | Result, keyword, opening and closing parenthesis, then the end of each attribute and whether to drop it |
| 1 | Symbol tables, parameter tokens and EOF | Start, end, colon and codec for each parameter |
| 2 | Symbol tables, template tokens and EOF | Position, codec, form, closing parenthesis, companion flag and argument count for each path, followed by the argument ranges |
| 3 | A member name and EOF | Zero for an unknown name, or 1 to 4 for `storage`, `group_size`, `elems_per_word` and `num_companions` |

The symbol tables start with four little-endian words that count codecs, bindings, methods and codec parameters. One word per method gives its arity. One word per codec parameter gives its number of companions. Identifier tokens for all names follow. A binding hides a codec with the same name. Codec indices start at one, and zero copies the parameter unchanged.

Result 0 rejects a definition that is not a generic kernel. Results 1 and 2 describe a template without and with a parameter list. Result 3 marks a list that never closes. Path forms 0 and 1 are constants and calls. Forms 2 and 3 mark an unknown method and an unfinished call. Rust reports these errors only when expansion reaches the path, so an earlier error still comes first.

[Rust](../../../crates/laminar-core/src/lang/generics/assemble.rs) checks that each plan accounts for every token before it builds the kernel. It owns the codec definitions and constructs the companion parameters. Earlier snapshots use the Rust planner. The [differential tests](../../../crates/laminar-runtime/tests/host_assembly.rs) compare 3,000 damaged parameter lists and calls with Rust and execute codec methods through Keel. The [protocol tests](../../../crates/laminar-runtime/tests/host_parser/assemble.rs) cover malformed requests and replies.

### Check graphs and kernels in Laminar

Version 31 adds a [type checker](../../../host/compiler/parser/typecheck.lam). It infers the type of every value in a graph and checks calls, annotations and results. For intrinsic kernels it checks buffer shapes, scalar names and the launch grid.

```lam
graph block<B: dim = 1, H: dim = 1024>(
    x: Tensor<[B, H], f32>,
    w: Tensor<[4 * H, H], f32>,
) -> Tensor<[B, 4 * H], f32> {
    let y = linear(x, w);
    return y;
}
```

Laminar infers `Tensor<[B, 4 * H], f32>` for `y`. Save the example as `/tmp/block.lam` and check it with the built-in frontend.

```sh
laminar check /tmp/block.lam --frontend laminar
```

Two dimensions are equivalent if they simplify to the same expression, or if both have the same value under the default sizes. Sizes have 64 bits. Addition and multiplication saturate. A subtraction below zero, a division by zero and an inexact division have no value. `ceil_div` rounds up.

The [runtime](../../../crates/laminar-runtime/src/host/parser/typecheck.rs) sends `[255, 84, operation]`, followed by little-endian words. Operation 0 checks a graph and operation 1 checks a kernel. Names become numbers. The request starts with the number of names, the dimension parameters and a table of dimensions in postfix order. A shape is an encoding, a rank and the position of its first dimension in the table. In a graph, the first entry of the table is the constant 1, for results without a batch dimension.

| Operation | Request payload after the table | Reply payload |
|---|---|---|
| 0 | Inputs, outputs, statements with the interface of each called kernel, and returned names | Issue, then the result types of each statement |
| 1 | Buffers, scalar names and an optional grid | Issue |

Replies start with `[31, operation]`. An issue has five words: a code, a kind of position or rule, two positions and a detail. Code 0 means success. Later words are the inferred types, each with an encoding, a rank and table positions. A failed graph includes the types up to the statement that failed.

[Rust](../../../crates/laminar-core/src/lang/typecheck/check.rs) resolves the called kernels, checks that the reply fits the definition and writes the diagnostics. It still checks duplicate definitions and kernels without an intrinsic body. Version 32 also [checks rewrites and tuning spaces](#check-rewrites-and-tuning-spaces-in-laminar), version 33 [checks scalar kernel bodies](#check-scalar-kernel-bodies-in-laminar), version 35 [checks descriptors](#check-descriptors-in-laminar), and version 36 [checks schedules](#check-schedules-in-laminar). Earlier snapshots use the Rust checker for everything. `check` is the only command that checks types with a Laminar frontend. The [differential tests](../../../crates/laminar-runtime/tests/host_typecheck.rs) compare 6,000 generated graphs and kernels with Rust and check dimension arithmetic across 64 bits. The [protocol tests](../../../crates/laminar-runtime/tests/host_parser/typecheck.rs) cover malformed requests and replies.

### Check rewrites and tuning spaces in Laminar

Version 32 adds a [rule checker](../../../host/compiler/parser/rules.lam). It infers the types of both patterns in a `rewrite`, checks the guard against the declared types and compares the results. For a `tune` block it checks names, value lists, defaults and constraints.

```lam
rewrite fuse_silu(x: Tensor<[B, H], f32>, y: Tensor<[B, H], f32>) {
    mul(silu(x), y) => silu_mul(x, y)
        where rank(x) == 2 && max_abs_err <= 1e-5;
}
```

Save the example as `/tmp/fuse.lam` and check it with the built-in frontend.

```sh
laminar check /tmp/fuse.lam --frontend laminar
```

The [runtime](../../../crates/laminar-runtime/src/host/parser/rules.rs) sends `[255, 85, operation]`. Replies start with `[32, operation]` and an issue of five words, as in version 31.

Operation 0 checks a rewrite. The request uses the numbered names and dimension table of the [type checker](#check-graphs-and-kernels-in-laminar). Names are numbered in alphabetical order, so the smallest unbound number is the name Rust reports. The table is followed by the tolerance, the parameters, the steps of both patterns and the comparisons in the guard. A step pushes the type of a variable, checks the attributes of a call or replaces its operands with its result. The reply lists the result type of each call.

Operation 1 checks a tuning space. The request holds text records that end with a zero byte.

| Tag | Record |
|---|---|
| 1 | Name of a parameter |
| 2 | A value, with a prefix of `i`, `b` or `n` for integers, Booleans and names |
| 3 | The default, or nothing. Ends the parameter |
| 4 | Start of a constraint |
| 5 | A name used by the constraint, with prefix `n` |
| 6 | A target property used by the constraint |
| 0 | End of the space |

Laminar owns the lists of schedule fields and target properties that a constraint can use. A [test](../../../crates/laminar-runtime/tests/host_rules.rs) compares both lists with Rust. The same file compares 6,000 generated rewrites and tuning spaces.

[Rust](../../../crates/laminar-core/src/lang/typecheck/rewrite.rs) checks that each reply fits the definition and writes the diagnostics. It still tests rewrites numerically and evaluates constraints for a target. Earlier snapshots use the Rust rules. The [protocol tests](../../../crates/laminar-runtime/tests/host_parser/rules.rs) cover malformed requests and replies.

### Check scalar kernel bodies in Laminar

Version 33 adds a [body checker](../../../host/compiler/parser/bodies.lam) for `map` and `reduce_rows` kernels. It checks that every name is in scope and that writes go to writable buffers. It checks where a body can use reductions, 2D indices and `once`.

```lam
kernel scale(act x: f32, out y: f32, param n: u32) {
    map i in 0..n {
        let mut v = x[i];
        for j in 0..2 {
            v = v * 2.0;
        }
        y[i] = v;
    }
}
```

Save the example as `/tmp/scale.lam` and check it with the built-in frontend.

```sh
laminar check /tmp/scale.lam --frontend laminar
```

The parser calls the checker before it lowers a body, after templates and helper calls are expanded. The checker therefore also runs for `expand` and `emit`.

The [runtime](../../../crates/laminar-runtime/src/host/parser/bodies.rs) sends `[255, 86, 0]`, the number of names and a list of steps. Each step has four words. Names 0 and 1 are `grid_rows` and `grid_groups`, which only a computed bound can read. The steps follow the order of the checks. An assignment comes before its value, and a `let` comes after its value.

| Tag | Step | Words |
|---|---|---|
| 0 | Buffer parameter | name, writable, encoding |
| 1 | Scalar parameter | name |
| 2 | `map` | |
| 3 | `reduce_rows` | row, column, group plus one or zero |
| 4 | Name used as a bound | name |
| 5, 6 | Start and end of a computed bound | |
| 7 | Index of the domain | name |
| 8, 9 | Read of a variable, load from a buffer | name |
| 10, 11 | 2D index, reduction | |
| 12, 13, 14 | `let`, `let mut`, assignment | name |
| 15, 16 | Store, atomic addition | name |
| 17, 18 | Scope of `once`, scope of a branch | |
| 19 | Scope of a loop | name of the index |
| 20 | End of a scope | |

The reply is `[33, 0, issue, step]`. The checker keeps a log of the bindings in each scope and restores the outer ones when the scope ends.

[Rust](../../../crates/laminar-core/src/dsl/scalar_ir/check.rs) keeps its own checker, writes the diagnostics and repeats the check when it lowers the body. A [test](../../../crates/laminar-runtime/tests/host_bodies.rs) compares both checkers on 6,000 generated bodies. Earlier snapshots use only the Rust checker. Version 35 also [checks descriptors](#check-descriptors-in-laminar). Version 36 [checks schedules](#check-schedules-in-laminar). Version 37 [checks the lowered block kernel](#check-uniformity-in-laminar). The [protocol tests](../../../crates/laminar-runtime/tests/host_parser/bodies.rs) cover malformed requests and replies.

### Check descriptors in Laminar

Version 35 has a [descriptor checker](../../../host/compiler/parser/specs.lam) for the bodies `scan`, `contract`, `tiled_gemm` and `utility_desc`. It checks that bindings name declared parameters, that sizes and formats are supported, and that the epilogue reads only available values. It also checks the structure of `intrinsic` kernels. Version 36 adds `attention_desc` and `moe_desc`.

```lam
kernel project(act bias: f32) {
    contract dense_gemv(m = 4, k = 8, weight = f32, act = f32, out = f32) {
        epilogue {
            acc + load_scalar(bias, row)
        }
    }
}
```

Save the example as `/tmp/project.lam` and check it with the built-in frontend.

```sh
laminar check /tmp/project.lam --frontend laminar
```

The [runtime](../../../crates/laminar-runtime/src/host/parser/specs.rs) sends `[255, 86, operation]`, then words of four bytes.

| Operation | Request | Words |
|---|---|---|
| 1 | Scan | number of names, kind, mode, rows per block, kernel size, dilation, state encoding, Householder rank, 15 fields |
| 2 | Contraction | number of names, geometry, three encodings, eight sizes |
| 3 | Tiled matrix product | number of names, three tile sizes, stages, three encodings, four flags, number of extra parameters, three sizes |
| 4 | Utility | operator, input encoding, output encoding |
| 5 | Intrinsic kernel | length of the name, numbers of targets, buffers and scalars, three grid sizes, then the length of each buffer name and of each scalar type and name |
| 6 | Attention | operator, cache encoding, then the head size and the numbers of query heads, cache heads and splits |
| 7 | Mixture of experts | operator, router mode, then the number of experts, `top_k`, hidden size and intermediate size |

Kernel size, dilation and the sizes in operations 2, 3, 6 and 7 use two words each. A field holds a name plus one, or zero when it is not bound. Names 0 to 5 are the empty name, `acc`, `outer_scale`, `gate`, `up` and `routed`.

Operations 1 to 3 continue with the number of parameters, then the parameters and the epilogue as steps of four words. The parameters include those that a contraction or a tiled matrix product adds.

| Tag | Step | Words |
|---|---|---|
| 0, 1 | Buffer parameter, scalar parameter | name |
| 2 | Tile load | name |
| 3 | Tile load through a pointer | |
| 4 | Scalar load | name |
| 5, 6 | Read of a parameter, read of a variable | name |
| 7 | Reduction | |
| 8 | Macro | operator, number of arguments |
| 9, 10 | Parameter in an index, loop variable in an index | name |
| 11 | Load in an index | name |

The reply is `[35, operation, issue, position]`, or starts with 36 for operations 6 and 7. The position is a parameter, a field, a size or an epilogue step. Laminar owns the supported formats, the required fields of each mode, the size limits and the number of macro arguments.

Both checkers look up every name in every index of an epilogue, including `select_idx` conditions and `float_idx`.

Rust keeps its own checkers for [scans](../../../crates/laminar-core/src/dsl/scan_ir/check.rs), [contractions](../../../crates/laminar-core/src/dsl/contract_ir/check.rs), [tiled matrix products](../../../crates/laminar-core/src/dsl/tiled_gemm_ir/check.rs), [utilities](../../../crates/laminar-core/src/dsl/utility_ir.rs), [intrinsic kernels](../../../crates/laminar-core/src/dsl/ext.rs), [attention](../../../crates/laminar-core/src/dsl/attention_ir/check.rs) and [mixtures of experts](../../../crates/laminar-core/src/dsl/moe_ir/check.rs). It writes the diagnostics and repeats the check. A [test](../../../crates/laminar-runtime/tests/host_specs.rs) compares both checkers on 18,000 generated descriptors and on every format and macro. `check` is the only command that uses the Laminar checker. Earlier snapshots use only the Rust checkers, including version 34, which has another layout for scans. The [protocol tests](../../../crates/laminar-runtime/tests/host_parser/specs.rs) cover malformed requests and replies.

### Check schedules in Laminar

Version 36 adds a [schedule checker](../../../host/compiler/parser/limits.lam). It checks block, tile, pipeline and occupancy settings for every kernel. With `--arch`, it also checks the load policy, matrix instruction, dependent launch, clusters, vector width and shared memory against the target. An intrinsic kernel must have an implementation that the target can run.

```lam
kernel copy(act x: f32, out y: f32, param n: u32) {
    schedule { threads: 64, tile: (1, 1, 1), mma: metal_simdgroup_8x8 }
    map i in 0..n {
        y[i] = x[i];
    }
}
```

Save the example as `/tmp/copy.lam` and check it for a target that supports the matrix instruction.

```sh
laminar check /tmp/copy.lam --frontend laminar --arch metal
```

The [runtime](../../../crates/laminar-runtime/src/host/parser/limits.rs) sends `[255, 86, 8]`, then 28 words of four bytes.

| Words | Content |
|---|---|
| 0 | Target plus one, or zero without `--arch` |
| 1 to 10 | Threads, rows per warp, three tile sizes, split factor, unroll factor, vector width, stages, preloaded stages |
| 11 to 13 | Blocks per multiprocessor, spills, shared memory carveout |
| 14, 15 | Swizzle, size of its group |
| 16 to 18 | Whether warps have roles, producers, consumers |
| 19 to 23 | Load policy, dependent launch, reduction scope, cluster size, matrix instruction |
| 24, 25 | Backend of the intrinsic implementation, lowest CUDA version |
| 26, 27 | Shared memory in bytes, low word first |

Laminar owns the limits of each target. Rust still estimates the shared memory that a kernel needs and finds the intrinsic implementation for the target. The reply is `[36, 8, issue, 0]`.

Rust keeps [its own checker](../../../crates/laminar-core/src/dsl/schedule/check.rs), writes the diagnostics and repeats the check. A [test](../../../crates/laminar-runtime/tests/host_limits.rs) compares both checkers for every target with every matrix instruction and load policy, on 8,000 generated schedules and on 8,000 generated attention and expert descriptors. `check` is the only command that uses the Laminar checker. Earlier snapshots use only the Rust checker. The [protocol tests](../../../crates/laminar-runtime/tests/host_parser/limits.rs) cover malformed requests and replies.

### Check uniformity in Laminar

Every block kernel goes through four passes after lowering. Version 37 has the [first pass](../../../host/compiler/parser/uniform.lam) in Laminar. All threads of a block must agree on collective control flow, because a thread that takes another path never reaches the next barrier. The pass therefore finds the values that differ between threads. It rejects them in early returns, uniform branches and loops, tail guards and the operands of tile operations.

```lam
kernel copy(act x: f32, out y: f32, param n: u32) {
    schedule { threads: 32 }
    block {
        if_uniform (bid_x() >= n) { return; }
        for_uniform i in 0u..n {
            y[i] = x[i];
        }
    }
}
```

Save the example as `/tmp/copy_block.lam` and check it with the built-in frontend.

```sh
laminar check /tmp/copy_block.lam --frontend laminar
```

The check fails if the condition reads `tid_x()`. The pass also covers `map` and `reduce_rows` kernels, because they become block kernels.

A value has one of three levels. It is the same in the whole block, the same in a warp, or different in each lane. An expression takes the widest level of its operands. An assignment under a lane condition takes the level of the condition too. An element of a `local` array always differs in each lane.

The [runtime](../../../crates/laminar-runtime/src/host/parser/uniform.rs) sends `[255, 86, 9]`, the number of names and a list of steps with two words each. Expressions are in postfix order.

| Tag | Step | Word |
|---|---|---|
| 0 | Constant | |
| 1, 2 | Read of a variable, thread or block coordinate | name, coordinate |
| 3 | Combination of the last operands | number of operands |
| 4 | Load at an index | memory space |
| 5 | Quantized read of two bases, a block, a block count and an element | whether an outer scale follows |
| 6 | Warp reduction | |
| 7, 8 | Declaration, assignment | name |
| 9, 10 | Value that differs between lanes, result of a block reduction | name |
| 11, 12 | Early return, operand or guard of a collective operation | |
| 13, 14 | Uniform branch, uniform loop | name of the index |
| 15, 16 | Lane branch, lane loop | name of the index |
| 17, 18 | Else, end of a scope | |

The checker runs each loop body twice, so a condition sees values that a later statement of the same loop assigns. After a uniform branch, a variable keeps the widest level from before the branch and from both arms.

The reply is `[37, 9, issue, step, a, b, c]`. The last three words are the levels of the bounds and step of a loop. Other issues use only the first.

[Rust](../../../crates/laminar-core/src/dsl/block_passes/pass1.rs) keeps its own pass, writes the diagnostics and repeats the check. It still specializes and optimizes the kernel first. A [test](../../../crates/laminar-runtime/tests/host_uniform.rs) compares both passes on 12,000 generated kernels and on the standard kernels. `check` is the only command that uses the Laminar pass. Earlier snapshots use only the Rust pass. The [protocol tests](../../../crates/laminar-runtime/tests/host_parser/uniform.rs) cover malformed requests and replies.

### Synthesize barriers in Laminar

A barrier must order the memory that earlier statements wrote. Version 38 has the [second pass](../../../host/compiler/parser/barriers.lam) in Laminar. It follows writes and asynchronous copies through a block kernel and works out which memory each barrier orders. It also adds a barrier after a block reduction when another reduction may reuse its scratch buffer.

```lam
kernel reverse(act x: f32, out y: f32) {
    schedule { threads: 32 }
    block {
        shared tile: [f32; 32];
        async_copy(tile[tid_x()], x[tid_x()], 4);
        async_commit();
        async_wait(0);
        sync(cta, shared);
        y[tid_x()] = tile[31u - tid_x()];
    }
}
```

Save the example as `/tmp/reverse.lam` and check it with the built-in frontend.

```sh
laminar check /tmp/reverse.lam --frontend laminar
```

The check fails without the `sync` statement, because a thread could read an element before another thread has copied it. The pass rejects four mistakes:

- a read of shared memory while a copy may be pending
- a kernel that ends with a pending copy, including one that `async_wait(1)` leaves pending
- a read of a mutable buffer before `pdl_wait`, when the kernel starts before an earlier kernel ends
- an early return before `pdl_wait` in such a kernel, if it writes memory

The [runtime](../../../crates/laminar-runtime/src/host/parser/barriers.rs) sends `[255, 86, 10]`, four header words and a list of steps with two words each. The header says whether the kernel waits for others, whether it has shared memory, whether its buffers are read-only (0), writable (1) or not declared (2), and how many scratch buffers it has.

| Tag | Step | Word |
|---|---|---|
| 0 | Read of global memory | whether the buffer is mutable |
| 1 | Read of shared memory | |
| 2 | Write | memory space |
| 3, 4 | Asynchronous copy, commit | |
| 5 | Wait for copies | groups that may stay pending |
| 6, 7 | `pdl_wait`, early return | |
| 8 | Barrier | scope + 4 × memory space + 16 × kind |
| 9 | Block reduction | 2 × scratch buffer + whether a barrier follows |
| 10, 11 | Branch, uniform loop | |
| 12 | Lane loop or a body that may be skipped | |
| 13, 14 | Else, end of a scope | |

The pass runs each uniform loop twice, so a barrier at the start of the body also orders writes from its end. After a branch it assumes the worse state of both arms.

The reply is `[38, 10, issue, step]` followed by one word for each barrier and reduction. For a barrier, bit 0 orders shared memory, bit 1 orders global memory and bit 2 waits for all copies first. For a reduction, the word says whether a barrier follows. The runtime stores these results in the kernel.

[Rust](../../../crates/laminar-core/src/dsl/block_passes/pass2.rs) keeps its own pass, writes the diagnostics and repeats the check. It also runs the passes for alignment and shared memory. A [test](../../../crates/laminar-runtime/tests/host_barriers.rs) compares the resulting kernels on 12,000 generated kernels and on the standard kernels. `check` is the only command that uses the Laminar pass. Earlier snapshots use only the Rust pass. The [protocol tests](../../../crates/laminar-runtime/tests/host_parser/barriers.rs) cover malformed requests and replies.

### Use the built-in frontend

Pass `--frontend laminar` to `check`, `fmt`, `emit`, `expand` or `symbols` to run the [lexer](#tokenize-kernel-source-in-laminar) and [parser](#parse-module-declarations-in-laminar) without building snapshots. The default is `--frontend rust`.

```sh
laminar check --frontend laminar stdlib/*.lam stdlib/core/*.lam
laminar emit /tmp/affine.lam --arch metal --frontend laminar
```

The binary contains the [source of both passes](../../../crates/laminar-runtime/src/host/builtin.rs). The Rust seed compiles them on each run in a few milliseconds. The [bootstrap script](#rebuild-from-a-saved-compiler) checks that the Laminar compiler produces the same bytecode. An error in the Laminar frontend stops the command. It never retries with Rust.

Keel then compiles the bytecode to native code. That dominates the first run. Later runs load a [saved image](../../../crates/laminar-runtime/src/host/image_cache.rs) from `$LAMINAR_CACHE_DIR/kernels`, or `~/.cache/laminar/kernels` by default. A digest ties each image to the program and to the path, size and modification time of the executable that wrote it. A rebuilt or moved compiler replaces the image. Protect this directory like any other directory of executables. A command still works if it cannot write there. A build without Keel runs the passes in the VM and saves nothing.

Use file paths. Names of standard library kernels, `--stdlib` and `--host-entry` still require the Rust frontend. The [CLI tests](../../../crates/laminar-cli/tests/builtin_frontend.rs) compare output and diagnostics with Rust.

### Emit kernels with a saved frontend

`laminar emit` accepts the same lexer and parser snapshots as `check`. It passes the parsed kernel directly to the backend. Use a file path and select a kernel with `--kernel` when the file contains several definitions. The saved frontend also handles imported files, sibling preludes and template expansions.

Save this kernel as `/tmp/affine.lam`. Its tuning constraint keeps thread counts that are multiples of 32 and at least as large as the target subgroup.

```lam
kernel affine(act x: f32, out y: f32, param n: u32) {
    map i in 0..n { y[i] = x[i] * 2.0 + 1.0; }
    tune {
        threads in [32, 64, 128] default 64;
        where threads >= target.subgroup_size && threads % 32 == 0;
    }
}
```

```sh
laminar emit /tmp/affine.lam --keel --lexer-bytecode /tmp/laminar_lexer.json --parser-bytecode /tmp/laminar_parser.json --out /tmp/affine.keel
laminar emit /tmp/affine.lam --arch cpu-neon --lexer-bytecode /tmp/laminar_lexer.json --parser-bytecode /tmp/laminar_parser.json --out /tmp/affine.cc
```

`--keel` selects Keel IR as the output for the kernel. `--lowerer-bytecode` selects a saved lowerer for running the compiler passes themselves. The [CLI tests](../../../crates/laminar-cli/tests/general_lexer.rs) check both paths. Rust still assembles kernel IR, resolves recipes and emits the backend output.

The CPU intrinsic emitter inserts an `epilogue` at the `// @EPILOGUE` marker in an intrinsic body. For a scalar map, write the operation directly in the store expression, such as `y[i] = clamp(x[i], -3.0, 8.0);`.

### Compile multiple files

Pass each [function module](bootstrap-source.md#function-modules) explicitly with `--module FILE`. The following command uses the [rebuilt compiler snapshot](#rebuild-from-a-saved-compiler). Omit the `--compiler-bytecode` option to use the Rust reference.

```sh
laminar host host/examples/locations.lam --module host/stdlib/bytes.lam --module host/stdlib/words.lam --compiler-bytecode /tmp/laminar_next.json --input '"@ab\nπ@"'
```

The result is `[1,1,2,3]`. The second marker follows the two UTF-8 bytes of `π` on line two.

The CLI reads the entry file first. It appends one LF followed by the exact contents of each module file in argument order. The selected compiler parses the combined source. File names have no effect on module names or instruction offsets. The caller controls the files and their order. There is no automatic search path.

Use `--format` to print the combined program or `--emit-plan` to store it as a self-contained plan using the Rust frontend. Loading a plan needs no module arguments. The [CLI tests](../../../crates/laminar-cli/tests/host_modules.rs) cover file order, plan portability and diagnostics. During a direct compile the CLI maps errors to the file containing the offending byte. An input byte reported by a running program remains relative to that program's input.

Use `laminar symbols --host-entry main -p examples/host/bootstrap.lam 'lexer::*'` to find functions by their qualified names in a complete source file.

### Run programs using a saved compiler

Use a compatible snapshot to compile and execute sequential programs directly. The first example returns `[3,3,0]`. The second builds the map compiler from source and runs a map, producing `[6,13,20]`. The third runs the token scanner with a saved compiler.

```sh
laminar host examples/host/line_lengths.lam --compiler-bytecode /tmp/laminar_next.json --input '"one\ntwo\n"'
laminar host examples/host/map_compiler.lam --compiler-bytecode /tmp/laminar_next.json --map-source 'map i in 0..N { x[i] * 3 + i }' --input '[2,4,6]'
laminar host examples/host/token_spans.lam --compiler-bytecode /tmp/laminar_next.json --input '" 12+3 *"'
```

For a byte entry, `--input` accepts a JSON string, an array of bytes or an object containing only `src`. Use `--input-file` for raw bytes. The [line lengths example](bootstrap-source.md#borrowed-arguments) shares data across two helper calls.

The [CLI](../../../crates/laminar-cli/src/commands/host/sequential.rs) verifies the supplied instruction triples and the resulting program. It does not fall back to the Rust frontend on an unsupported construct. Use trusted compiler snapshots. The verifier checks bytecode structure and cannot establish that a compiler translates source correctly. Rust still supplies the loader, verifier and execution engine.

The [bootstrap tests](../../../crates/laminar-core/tests/host_bootstrap.rs) use the rebuilt compiler to compile the map compiler. They compare it against the seed, then check map results and failures. The [compiler corpus](../../../crates/laminar-core/tests/host_compiler_corpus.rs) covers name collisions, incomplete input and malformed tokens. The [standalone tests](../../../crates/laminar-cli/tests/host_rust.rs) compile the emitted Rust module and repeat self-compilation.

Use `--emit-bytecode` for a flat JSON array of instruction triples. To run the compiler on another file, pass `--input-file` with its path. The [host verifier](../../../crates/laminar-core/src/lang/host/sequential/mod.rs) checks slot types, stack effects and branches before execution. The [map verifier](../../../crates/laminar-core/src/lang/host/sequential/map.rs) requires a pure expression with valid source positions, at most 4,096 stack words and exactly one result. Execution reports the first failing lane in input order.

The [self-hosted grammar](bootstrap-source.md) includes [function modules](bootstrap-source.md#function-modules), [records and enum tags](bootstrap-source.md#records-and-enum-tags) and [checked collections and CPU calls](bootstrap-source.md#checked-collections-and-cpu-calls). For kernel programs the [saved parser](#parse-module-declarations-in-laminar) still relies on Rust for callee resolution, type checking, expansion, BlockIR construction and lowering. The map compiler accepts a separate expression grammar. Its output runs on the CPU word evaluator.
