# Compiler examples written in Laminar

The [bootstrap compiler](../../../examples/host/bootstrap.lam) reads an entry with the signature `fn main(src: u8[N]) -> Result<u32[_]>` followed by word functions or modules. It accepts its own source. The [stage comparison](../../../crates/laminar-core/tests/host_bootstrap.rs) starts with the [Rust seed](../../../crates/laminar-core/src/lang/host/sequential/parse.rs), then recompiles the compiler twice. Each stage must produce identical instructions, including byte offsets. The bootstrap covers a sequential subset of Laminar. [Native execution](compiler.md#native-execution) uses Keel on supported builds. The [Laminar verifier](compiler.md#verify-bytecode-in-laminar) checks saved compiler output. Rust supplies independent verification, reference lowering and storage services. The [native bootstrap](compiler.md#rebuild-the-frontend-and-keel-lowerer) also builds the Keel lowerer from Laminar source.

## Reading the source

- Declare mutable words from unsigned decimal literals and mutable vectors with `Vec::new()` before the first statement. Names use ASCII letters, digits and underscores. The first character must be a letter or underscore. The compiler reserves the words in the signature and the names of the control constructs, types and methods it recognizes.
- The lexer records the token kind, argument and starting byte in parallel vectors. Short keywords are encoded by accumulating ASCII bytes in base 128. For instance, `fn` has the value `102 * 128 + 110 = 13166`. Longer keywords use an additional suffix. For ordinary names, the bucket only narrows the search. The compiler checks the complete spelling before reusing a slot.
- Expressions use checked word arithmetic, comparisons, indexing and lengths. A stack holds pending operators and opening delimiters. Multiplication, division and remainder bind tighter than addition and subtraction. Comparisons bind last. All binary operators associate to the left.
- Statements include assignment, indexed writes, `push`, `ensure`, `if` with optional `else`, and `while`. A stack tracks open blocks. The compiler fills forward jump targets when it reaches a closing brace. The entry returns words with `Ok(vector)` or flattens records with `Ok(records.into_words())`.
- Each instruction occupies three words containing the opcode, argument and starting byte. Jump targets count instructions. Slot zero is the input. Other slots follow declaration order. Compiler input uses ASCII whitespace and has no comments.

## Functions and lexical scopes

The [running GCD example](../../../examples/host/functions.lam) computes the greatest common divisor of each prefix. Run `laminar host examples/host/functions.lam --input '[24,36,18,7]'` to get `[24,12,6,1]`.

```rust
fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 {
        return a;
    }
    return gcd(b, a % b);
}
```

A helper accepts immutable `u32` values and [borrowed arguments](#borrowed-arguments). It returns one word. An expression uses the result. A standalone call such as `find_lines(&src, &mut starts);` discards it. Calls evaluate arguments left to right. The compiler resolves call targets and checks argument counts after reading all definitions. This allows forward references and mutual recursion. Helpers have no implicit access to the entry's input, vectors or devices. A return must end its block. Each helper needs a final explicit `return`, even when both sides of an earlier conditional return.

Keep owned vectors in the initial declarations in `main`. Write `let value = expr;` for an immutable word or `let mut value = expr;` for a mutable word. A local becomes visible after its initializer. A nested block can shadow an outer name. Repeating a name in the same block fails. Loop locals are initialized on every iteration.

| Opcode | Argument and effect |
| --- | --- |
| 34 | Function header with parameter count |
| 35 | Call the function at an absolute instruction index |
| 36 | Return one word to the caller |
| 37, 38 | Read or assign a zero-based local slot |
| 39 | Bind a new slot from the top operand |
| 40 | Discard the specified number of block locals |

Parameters occupy the first slots in each call frame. The [verifier](../../../crates/laminar-core/src/lang/host/sequential/mod.rs) rejects jumps between functions, into expressions or across incompatible bindings. Both backends permit 1,024 active helper calls and report the byte of a call that exceeds the limit. The [function tests](../../../crates/laminar-core/tests/host_functions.rs) compare both compilers on original and formatted programs. The [bytecode tests](../../../crates/laminar-core/tests/host_frames.rs) also exercise malformed control flow directly.

## Function modules

Place a `mod` block after the entry. A module contains one or more word functions. Call a function in another module with `module::function(...)`.

```rust
fn main(src: u8[N]) -> Result<u32[_]> {
    let mut out = Vec::new();
    out.push(math::twice(src.len()))?;
    Ok(out)
}

mod math {
    fn twice(n: u32) -> u32 {
        return add(n, n);
    }

    fn add(a: u32, b: u32) -> u32 {
        return a + b;
    }
}
```

An unqualified call looks only in the caller's module. The entry and top-level helpers share the root scope. A module cannot call a root function. Move shared functions into a named module. Every module function is visible through its qualified name. A module name can also name a type or variable. Parentheses distinguish `Kind::value()` from `Kind::value`.

Modules can refer to one another in either order. Mutual recursion and argument borrowing work across modules. Repeating a module name or defining the same function twice in a module fails. Nested modules, visibility modifiers and module-local type declarations are outside this subset.

The [bootstrap compiler](../../../examples/host/bootstrap.lam) uses four modules. `lexer` reads tokens, `records` resolves layouts, `parser` handles declarations and expressions, and `code` emits instructions and links calls. Each function name indexes a chain of definitions keyed by module. Each pending call records its module and argument count. Resolution keeps the existing call instruction and places its source byte at the start of the qualifier. The [module tests](../../../crates/laminar-core/tests/host_modules.rs) compare instruction triples and diagnostics with the Rust seed.

### Host standard library

The [multi-file example](../../../host/examples/locations.lam) returns one-based line and byte column pairs for each `@` byte. Run it with [explicit module files](compiler.md#compile-multiple-files). The host library lives under `host/stdlib` so the kernel symbol scanner can continue to index the entire `stdlib` directory.

| Module function | Contract |
| --- | --- |
| [`bytes::find(&text, start, byte)`](../../../host/stdlib/bytes.lam) | Search from the inclusive byte offset. Return the input length on a miss. Check 301 rejects an offset beyond the input. Check 302 rejects a value above 255. |
| `bytes::line_starts(&text, &mut starts)` | Replace the destination with zero and the offset following each LF. Return the number of lines, including a final empty line after LF. |
| [`words::lower_bound(&values, key)`](../../../host/stdlib/words.lam) | Return the first index whose word is at least the key. |
| `words::upper_bound(&values, key)` | Return the first index whose word exceeds the key. |

The two word searches require ascending input. Both return the slice length when there is no matching index. Their shared helper `words::bound` takes a final flag selecting the lower bound at zero and the upper bound at one.

## Borrowed arguments

The [line lengths example](../../../examples/host/line_lengths.lam) first collects line starts from a byte slice, then measures each line using those starts. Run `laminar host examples/host/line_lengths.lam --input '"one\ntwo\n"'` to get `[3,3,0]`. The example counts bytes between LF separators. A final separator starts an empty line.

```rust
fn main(src: u8[N]) -> Result<u32[_]> {
    let mut starts = Vec::new();
    let mut lengths = Vec::new();
    find_lines(&src, &mut starts);
    measure(&starts, src.len(), &mut lengths);
    Ok(lengths)
}
```

| Parameter | Argument | Available operations |
| --- | --- | --- |
| `text: &[u8]` | `&src` | Read bytes as words and query the length |
| `values: &[u32]` | `&starts` | Read words and query the length |
| `dst: &mut Vec<u32>` | `&mut lengths` | Read, write by index, query the length, push, pop and truncate |

Each argument names a whole variable. A helper can forward a parameter with an explicit `&` or `&mut`. A mutable vector can be borrowed for reading. A read-only slice cannot be upgraded to a mutable vector. Borrowed arguments exclude subranges, record vectors and stored references. A helper cannot return a reference.

A borrow lasts from the evaluation of its argument through the return of its call. Several shared borrows may coexist. An exclusive borrow prevents another use of the same storage while the call is pending. For example, `write(&mut out, out.len());` fails even when the length is read by a nested helper. Save the length before the call. Once the call returns, the owner can use the vector again.

The [bootstrap compiler](../../../examples/host/bootstrap.lam) uses these rules internally. The entry owns all storage. `lexer::lex` writes token kinds, arguments and byte positions. `parser::parse_entry` and `parser::parse_signature` check declarations. `parser::expression` records the argument positions and access modes for open calls. `code::resolve_calls` compares them to the completed signatures and fills the targets. `code::emit` appends instruction triples to the shared output.

### Wire format

| Opcode | Argument and effect |
| --- | --- |
| 41, 42, 43 | Mark a byte slice, word slice or mutable word vector parameter by its zero-based position |
| 44, 45 | Borrow an entry slot for reading or writing |
| 46, 47 | Borrow a helper parameter again for reading or writing |
| 48, 49 | Query the length or read an element through a parameter |
| 50, 51 | Write an element or append one word through a mutable parameter |
| 52 | Discard a word result |

Parameter declarations immediately follow the function header in increasing parameter order. Unmarked positions still take words. Both backends use entry slot indices so a push may grow the allocation without invalidating a handle. Each declaration counts toward the instruction limit. All calls share one storage budget.

The [source tests](../../../crates/laminar-core/tests/host_borrows.rs) compare bytecode, error positions and behavior after rebuilding the compiler. The [verifier tests](../../../crates/laminar-core/tests/host_ref_frames.rs) exercise malformed signatures, pending borrows, invalid control flow and attempted reference escapes.

## Records and enum tags

Declare nonempty fieldless enums and records before the entry. Each field takes one word. Its type must be `u32` or a previously declared enum. Type names, field names and variable names have separate scopes. The [token scanner](../../../examples/host/token_spans.lam) uses this layout.

```rust
enum Kind { Number, Plus, Star }

struct Token {
    kind: Kind,
    start: u32,
    len: u32,
}
```

Declare storage with `let mut tokens = Vec::<Token>::new();` in the entry prefix. Append a complete value with `tokens.push(Token { kind: Kind::Plus, start: i, len: 1 })?;`. Supply fields in declaration order. An enum field requires a qualified variant of its declared type. The push evaluates all fields before appending them. Truncation can remove whole records. Individual fields cannot be overwritten.

Read a field with `tokens[i].kind`. Compare it with `Kind::Plus` or pass the tag to a word function. A qualified variant in an expression evaluates to its zero-based ordinal as a word. It carries no enum identity after evaluation. The length counts records. Returning `Ok(tokens.into_words())` exposes all fields in declaration order without padding.

The [compiler](../../../examples/host/bootstrap.lam) keeps one `Control` record per open branch. Each record holds the branch kind, jump target to fill, loop start and local count. Closing a block truncates the stack to the parent. Only the root record remains between functions.

Opcode 26 declares a record vector with the field count as its argument. A field read computes the word index with checked multiplication and addition. The existing push and return instructions use the declared width. The [record tests](../../../crates/laminar-core/tests/host_records.rs) compare complete instruction triples, exercise nested indices and check malformed declarations and incomplete inputs.

## Checked collections and CPU calls

Use `let word = values.pop()?;` to remove and return the last word. Popping an empty vector fails. Use `values.truncate(n)?;` to keep the first `n` elements. Passing the current length succeeds. Asking for more elements fails. Both errors point to the receiver name. A record vector supports truncation in records. Only word vectors support popping.

Both operations immediately release the removed words from the live word budget. The allocation may retain spare capacity. A helper needs an exclusive `&mut Vec<u32>` parameter. A pending shared borrow also prevents a pop while evaluating later arguments.

The compiler pops operators, argument counts and index metadata while parsing expressions. It truncates the list of active borrows as each call closes. It also clears the lexer's working vectors after assigning identifiers.

Create one CPU with `let workers = Cpu::new()?;` at the end of the entry declarations. Supply the executor by name in a statement such as `keys = workers.unique(&keys)?;`. These [six operations](parallel.md#use-from-laminar) accept owned word vectors borrowed for the call. The result replaces the destination after success. The CPU stays in the entry. A local with the same name hides it until the block closes.

| Opcode | Effect |
| --- | --- |
| 27 | Create the entry CPU |
| 28, 29 | Radix sort or stable unique |
| 30, 31 | Histogram or scatter |
| 32, 33 | Segmented inclusive or exclusive scan |
| 53, 54 | Truncate an owned vector or mutable vector parameter |
| 55, 56 | Pop from an owned word vector or mutable vector parameter |

CPU instructions name the destination slot. Immediately preceding constant instructions carry input slot numbers or a literal histogram bin count. The [collection tests](../../../crates/laminar-core/tests/host_collections.rs) compare code and runtime errors against the seed. The [verifier tests](../../../crates/laminar-core/tests/host_storage_frames.rs) check malformed instructions and storage budgets directly.

## Quoted text

Use `out.push_str("hello\n")?;` on an owned word vector or a helper's `&mut Vec<u32>`. It appends one word per UTF-8 byte. For example, `out.push_str("π")?;` appends `207` and `128`. The argument must be a double-quoted literal. It accepts `\n`, `\r`, `\t`, `\0`, `\"` and `\\` escapes. Raw strings and record vectors are unsupported.

Each byte becomes a constant followed by a checked push, with both locations pointing at the receiver. An empty literal emits no instructions. The [Keel lowerer](../../../host/compiler/keel.lam) uses this operation for instruction text and prints numbers separately.

## Compiling a map

The [map compiler](../../../examples/host/map_compiler.lam) is written in the bootstrap subset. It accepts a map over `0..N` with lane index `i` and input `x[i]`. It also accepts line comments and nested block comments between tokens. It emits only the expression's postfix instructions. In this format opcode 4 loads either the input value from slot 0 or the index from slot 1.

For `map i in 0..N { x[i] * 3 + i }`, the output groups into five instructions.

| Operation | Opcode | Argument | Source byte |
| --- | ---: | ---: | ---: |
| Load `x[i]` | 4 | 0 | 16 |
| Push `3` | 3 | 3 | 23 |
| Multiply | 12 | 0 | 21 |
| Load `i` | 4 | 1 | 27 |
| Add | 10 | 0 | 25 |

## Diagnostics

Each compiler calls `ensure(condition, code, position)?`. The source byte identifies the offending token in the input. Positions start at zero and include whitespace and comments. End of input has the position of the byte just past the last character. The program byte identifies the check inside the compiler. The [corpus tests](../../../crates/laminar-core/tests/host_compiler_corpus.rs) exercise collisions, truncated inputs and malformed tokens.

| Code | Bootstrap compiler |
| --- | --- |
| 101, 102 | Unsupported byte or decimal literal outside the word range |
| 103 | Unexpected function signature |
| 104, 105 | Missing `mut` or invalid or duplicate local name |
| 106, 107, 108 | Missing assignment operator, invalid initializer or missing semicolon |
| 109 | End of input before the return |
| 110, 111 | Invalid return syntax or expected an owned vector |
| 112, 113 | Unmatched closing brace or missing opening brace |
| 114, 115 | Malformed `ensure` or undeclared name |
| 116, 117 | Invalid vector update or unexpected statement |
| 118, 119 | Missing operand or invalid vector read |
| 120, 121, 122 | Missing closing parenthesis, closing bracket or question mark |
| 123, 124 | Invalid or missing word return or assignment to an immutable local |
| 125, 126 | Invalid helper signature or duplicate definition |
| 127, 128 | Unknown function or wrong argument count |
| 129, 130 | Invalid borrowed parameter or argument |
| 131, 132 | Conflicting access or argument type mismatch |
| 133, 134 | Malformed declaration or name, or duplicate or reserved type |
| 135, 136 | Duplicate field or variant, or unsupported field type |
| 137, 138 | Invalid enum variant or field access |
| 139, 140 | Invalid record type or update, or malformed constructor fields |
| 141, 142 | Invalid CPU constructor, executor or destination |
| 143, 144 | Unknown CPU operation or invalid arguments |
| 145 | Pop requires a mutable word vector |
| 146, 147 | Invalid module boundary or duplicate module name |
| 148, 149 | Expected a complete quoted literal or encountered an unknown escape |

| Code | Map compiler |
| --- | --- |
| 201 | Unterminated block comment at the opening delimiter |
| 202 | Unsupported byte outside a comment |
| 203 | Decimal literal outside the word range |
| 204 | Unknown identifier |
| 205 | Expected `map i in 0..N {` |
| 206 | Missing operand |
| 207 | Expected `x[i]` |
| 208 | Expected an operator or the closing brace |
| 209 | Unexpected token after the map |
| 210 | Missing closing parenthesis |
