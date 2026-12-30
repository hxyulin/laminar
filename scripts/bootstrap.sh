#!/usr/bin/env bash
# Build the sequential compiler from a trusted snapshot. Only verified JSON
# goes to stdout so the caller can save it as the next compiler.
set -euo pipefail

native=0
if [[ ${1:-} == --native ]]; then
    native=1
    shift
fi

if (( $# < 1 )); then
    echo 'usage: scripts/bootstrap.sh [--native] PREVIOUS.json [BRIDGE.lam ...] > NEXT.json' >&2
    exit 2
fi

root=$(cd "$(dirname "$0")/.." && pwd)
cli=${LAMINAR_BIN:-"$root/target/release/laminar"}
work=$(mktemp -d "${RAMTMP:-/tmp}/laminar_bootstrap.XXXXXX")
trap 'rm -rf "$work"' EXIT
cp "$1" "$work/compiler.json"
shift

# A bridge understands new syntax while still using the previous syntax.
for bridge in "$@"; do
    "$cli" host "$bridge" --compiler-bytecode "$work/compiler.json" --emit-bytecode > "$work/bridge.json"
    mv "$work/bridge.json" "$work/compiler.json"
done

cp "$root/examples/host/bootstrap.lam" "$work/bootstrap.lam"
# Stage one can upgrade a frontend that cannot yet parse the other passes.
"$cli" host "$work/bootstrap.lam" --compiler-bytecode "$work/compiler.json" --emit-bytecode > "$work/first.json"
cp "$root/host/compiler/verify.lam" "$work/verify.lam"
cp "$root/host/compiler/lexer.lam" "$work/lexer.lam"
cp "$root/host/compiler/parser.lam" "$work/parser.lam"
cp "$root/host/compiler/parser/definitions.lam" "$work/definitions.lam"
cp "$root/host/compiler/parser/generics.lam" "$work/generics.lam"
cp "$root/host/compiler/parser/graphs.lam" "$work/graphs.lam"
cp "$root/host/compiler/parser/kernels.lam" "$work/kernels.lam"
cp "$root/host/compiler/parser/scalars.lam" "$work/scalars.lam"
cp "$root/host/compiler/parser/clauses.lam" "$work/clauses.lam"
cp "$root/host/compiler/parser/schedules.lam" "$work/schedules.lam"
cp "$root/host/compiler/parser/descriptors.lam" "$work/descriptors.lam"
cp "$root/host/compiler/parser/tiles.lam" "$work/tiles.lam"
cp "$root/host/compiler/parser/blocks.lam" "$work/blocks.lam"
cp "$root/host/compiler/parser/bindings.lam" "$work/bindings.lam"
cp "$root/host/compiler/parser/block_calls.lam" "$work/block_calls.lam"
cp "$root/host/compiler/parser/block_exprs.lam" "$work/block_exprs.lam"
cp "$root/host/compiler/parser/block_flow.lam" "$work/block_flow.lam"
cp "$root/host/compiler/parser/block_memory.lam" "$work/block_memory.lam"
cp "$root/host/compiler/parser/block_tiles.lam" "$work/block_tiles.lam"
cp "$root/host/compiler/parser/block_views.lam" "$work/block_views.lam"
cp "$root/host/compiler/parser/block_helpers.lam" "$work/block_helpers.lam"
cp "$root/host/compiler/parser/inline.lam" "$work/inline.lam"
cp "$root/host/compiler/parser/inline_plan.lam" "$work/inline_plan.lam"
cp "$root/host/compiler/parser/signatures.lam" "$work/signatures.lam"
cp "$root/host/compiler/parser/constant.lam" "$work/constant.lam"
cp "$root/host/compiler/parser/values.lam" "$work/values.lam"
cp "$root/host/compiler/parser/specialize.lam" "$work/specialize.lam"
cp "$root/host/compiler/parser/text.lam" "$work/text.lam"
cp "$root/host/compiler/parser/expand.lam" "$work/expand.lam"
cp "$root/host/compiler/parser/assemble.lam" "$work/assemble.lam"
cp "$root/host/compiler/parser/typecheck.lam" "$work/typecheck.lam"
cp "$root/host/compiler/parser/rules.lam" "$work/rules.lam"
cp "$root/host/compiler/parser/bodies.lam" "$work/bodies.lam"
cp "$root/host/compiler/parser/specs.lam" "$work/specs.lam"
cp "$root/host/compiler/parser/limits.lam" "$work/limits.lam"
cp "$root/host/compiler/parser/uniform.lam" "$work/uniform.lam"
cp "$root/host/compiler/parser/barriers.lam" "$work/barriers.lam"
"$cli" host "$work/verify.lam" --compiler-bytecode "$work/first.json" --emit-bytecode > "$work/first-verifier.json"
if (( native )); then
    cp "$root/host/compiler/keel.lam" "$work/keel.lam"
    "$cli" host "$work/keel.lam" --compiler-bytecode "$work/first.json" \
        --verifier-bytecode "$work/first-verifier.json" --emit-bytecode > "$work/first-lowerer.json"
fi

run_stage() {
    local stage=$1 source=$2
    shift 2
    if [[ $source == "$work/parser.lam" ]]; then
        set -- --module "$work/definitions.lam" --module "$work/generics.lam" \
            --module "$work/graphs.lam" --module "$work/kernels.lam" \
            --module "$work/scalars.lam" --module "$work/clauses.lam" \
            --module "$work/schedules.lam" --module "$work/descriptors.lam" \
            --module "$work/tiles.lam" --module "$work/blocks.lam" --module "$work/bindings.lam" \
            --module "$work/block_calls.lam" --module "$work/block_exprs.lam" \
            --module "$work/block_flow.lam" --module "$work/block_memory.lam" \
            --module "$work/block_tiles.lam" --module "$work/block_views.lam" \
            --module "$work/block_helpers.lam" --module "$work/inline.lam" \
            --module "$work/inline_plan.lam" --module "$work/signatures.lam" \
            --module "$work/constant.lam" --module "$work/values.lam" \
            --module "$work/specialize.lam" --module "$work/text.lam" --module "$work/expand.lam" \
            --module "$work/assemble.lam" --module "$work/typecheck.lam" \
            --module "$work/rules.lam" --module "$work/bodies.lam" \
            --module "$work/specs.lam" --module "$work/limits.lam" \
            --module "$work/uniform.lam" --module "$work/barriers.lam" "$@"
    fi
    if (( native )); then
        set -- --lowerer-bytecode "$work/$stage-lowerer.json" "$@"
    fi
    "$cli" host "$source" --compiler-bytecode "$work/$stage.json" \
        --verifier-bytecode "$work/$stage-verifier.json" "$@"
}

rebuild_pass() {
    local previous=$1 next=$2 source=$3 suffix=$4
    run_stage "$previous" "$work/$source.lam" --emit-bytecode > "$work/$next$suffix.json"
    cmp "$work/$previous$suffix.json" "$work/$next$suffix.json" >&2
    if (( native )); then
        run_stage "$previous" "$work/$source.lam" --emit-keel > "$work/$next$suffix.keel"
        if [[ $next == third ]]; then
            cmp "$work/$previous$suffix.keel" "$work/$next$suffix.keel" >&2
        fi
    fi
}

rebuild() {
    rebuild_pass "$1" "$2" bootstrap ""
    rebuild_pass "$1" "$2" verify -verifier
    rebuild_pass "$1" "$2" lexer -lexer
    rebuild_pass "$1" "$2" parser -parser
    if (( native )); then
        rebuild_pass "$1" "$2" keel -lowerer
    fi
}

run_stage first "$work/lexer.lam" --emit-bytecode > "$work/first-lexer.json"
run_stage first "$work/parser.lam" --emit-bytecode > "$work/first-parser.json"
rebuild first second
rebuild second third

# Check a separate CPU program so a compiler emitting constant code fails.
result=$(run_stage third "$root/examples/host/vocabulary.lam" --input '"banana"')
if [[ $result != '[97,98,110]' ]]; then
    echo "Unexpected vocabulary result $result" >&2
    exit 1
fi

# Compile a program with separately supplied host library modules.
result=$(run_stage third "$root/host/examples/locations.lam" \
    --module "$root/host/stdlib/bytes.lam" --module "$root/host/stdlib/words.lam" \
    --input '"@ab\n  @"')
if [[ $result != '[1,1,2,3]' ]]; then
    echo "Unexpected source locations $result" >&2
    exit 1
fi

# Require the type grammar even though the CLI also accepts older parsers.
# For an integer + integer * integer, the postfix events must multiply first.
result=$(run_stage third "$work/parser.lam" --input '[255,1,2,16,2,18,2,0]')
if [[ $result != '[2,5,0,1,0,1,2,1,4,5,3,3,1]' ]]; then
    echo "Unexpected dimension parse $result" >&2
    exit 1
fi

# Require version 3 to recognize #[pdl] and identify its keyword.
result=$(run_stage third "$work/parser.lam" --input '[255,5,5,6,1,112,100,108,0,7,0]')
if [[ $result != '[3,4,0,0,21,2]' ]]; then
    echo "Unexpected kernel attribute parse $result" >&2
    exit 1
fi

# Check the graph signature (x: T) -> (T, T) independently of name resolution.
result=$(run_stage third "$work/parser.lam" --input '[255,8,8,1,120,0,13,1,84,0,9,34,8,1,84,0,12,1,84,0,9,0]')
if [[ $result != '[4,11,0,40,1,11,3,41,4,42,5,11,7,41,8,11,9,41,10]' ]]; then
    echo "Unexpected graph signature parse $result" >&2
    exit 1
fi

# Check the tensor argument and postfix dimension in f(x, k = N + 1);
result=$(run_stage third "$work/parser.lam" --input '[255,11,1,102,0,8,1,120,0,12,1,107,0,15,1,78,0,16,2,9,14,0]')
if [[ $result != '[5,11,0,0,45,0,46,2,49,4,2,6,1,8,3,7,54,9]' ]]; then
    echo "Unexpected graph expression parse $result" >&2
    exit 1
fi

# Check both sides and the full extent of rewrite r() { x => x; }
result=$(run_stage third "$work/parser.lam" --input '[255,13,1,114,101,119,114,105,116,101,0,1,114,0,8,9,10,1,120,0,35,1,120,0,14,11,0]')
if [[ $result != '[6,10,0,0,55,1,57,5,59,6,57,7]' ]]; then
    echo "Unexpected rewrite parse $result" >&2
    exit 1
fi

# Require the definition module to parse fn f() {} and codec C { storage: u8 }.
result=$(run_stage third "$work/parser.lam" --input '[255,14,1,102,110,0,1,102,0,8,9,10,11,0]')
if [[ $result != '[7,6,0,0,66,0,69,0,72,1,84,4,85,5]' ]]; then
    echo "Unexpected function parse $result" >&2
    exit 1
fi
result=$(run_stage third "$work/parser.lam" --input '[255,15,1,99,111,100,101,99,0,1,67,0,10,1,115,116,111,114,97,103,101,0,13,1,117,56,0,11,0]')
if [[ $result != '[7,7,0,0,66,0,86,0,72,1,84,2,87,3,92,5,85,6]' ]]; then
    echo "Unexpected codec parse $result" >&2
    exit 1
fi

# Check kernel g<T: dtype> {} and the expression in export g<2 + 3 * 4>.
result=$(run_stage third "$work/parser.lam" --input '[255,16,1,107,101,114,110,101,108,0,1,103,0,25,1,84,0,13,1,100,116,121,112,101,0,27,10,11,0]')
if [[ $result != '[8,9,0,0,97,0,72,1,73,3,98,5,84,7,85,8]' ]]; then
    echo "Unexpected template parse $result" >&2
    exit 1
fi
result=$(run_stage third "$work/parser.lam" --input '[255,17,1,101,120,112,111,114,116,0,1,103,0,25,2,16,2,18,2,27,14,0]')
if [[ $result != '[8,10,0,0,66,0,115,0,72,1,102,3,104,3,104,5,104,7,112,6,112,4,103,8,117,9]' ]]; then
    echo "Unexpected export parse $result" >&2
    exit 1
fi

# A whole graph request must consume graph g() -> () { return (); }.
result=$(run_stage third "$work/parser.lam" --input '[255,20,1,103,114,97,112,104,0,1,103,0,8,9,34,8,9,10,1,114,101,116,117,114,110,0,8,9,14,11,0]')
if [[ $result != '[9,13,0,0,72,1,131,2,42,4,138,7,84,7,136,8,137,9,138,12,85,12]' ]]; then
    echo "Unexpected graph definition parse $result" >&2
    exit 1
fi

# Route #[pdl] kernel g<T: dtype> as a template. The keyword is token 4
# and the deciding dtype marker is token 9.
result=$(run_stage third "$work/parser.lam" --input '[255,21,5,6,1,112,100,108,0,7,1,107,101,114,110,101,108,0,1,103,0,25,1,84,0,13,1,100,116,121,112,101,0,27,0]')
if [[ $result != '[10,7,4,9]' ]]; then
    echo "Unexpected declaration route $result" >&2
    exit 1
fi

# Read the header of kernel k(param n: u32) through its opening brace.
result=$(run_stage third "$work/parser.lam" --input '[255,22,1,107,101,114,110,101,108,0,1,107,0,8,1,112,97,114,97,109,0,1,110,0,13,1,117,51,50,0,9,10,11,0]')
if [[ $result != '[11,9,0,0,72,1,139,2,32,4,33,6,138,8,84,8]' ]]; then
    echo "Unexpected kernel request 22 result $result" >&2
    exit 1
fi

# Parse all three dimensions of the launch grid.
result=$(run_stage third "$work/parser.lam" --input '[255,23,1,103,114,105,100,0,8,1,78,0,12,2,12,2,9,14,0]')
if [[ $result != '[11,9,0,0,153,0,156,2,2,2,138,3,156,4,1,4,138,5,156,6,1,6,138,7]' ]]; then
    echo "Unexpected kernel request 23 result $result" >&2
    exit 1
fi

# Consume a complete inline CPU target with one body string.
result=$(run_stage third "$work/parser.lam" --input '[255,23,1,105,110,116,114,105,110,115,105,99,0,1,99,112,117,0,10,1,98,111,100,121,0,4,14,11,0]')
if [[ $result != '[11,7,0,0,155,0,157,1,84,2,165,3,85,6]' ]]; then
    echo "Unexpected kernel request 23 result $result" >&2
    exit 1
fi

# The scalar grammar must emit multiplication before addition in the assignment.
result=$(run_stage third "$work/parser.lam" --input '[255,24,1,105,0,1,105,110,0,41,21,21,2,10,1,120,0,15,2,16,2,18,2,14,11,0]')
if [[ $result != '[12,16,0,0,1,0,20,5,2,5,3,6,7,7,20,9,20,11,20,13,29,12,29,10,17,14,4,15]' ]]; then
    echo "Unexpected map assignment $result" >&2
    exit 1
fi

# A row reduction needs two independent bounds before its block.
result=$(run_stage third "$work/parser.lam" --input '[255,25,1,114,0,1,105,110,0,41,21,21,2,12,1,99,0,1,105,110,0,41,21,21,2,10,11,0]')
if [[ $result != '[12,15,0,0,1,0,20,5,2,5,1,7,20,12,2,12,3,13,4,14]' ]]; then
    echo "Unexpected row reduction $result" >&2
    exit 1
fi

# Preserve signed clamp bounds and the precedence of x + 2 * 3 < target.sm_count.
result=$(run_stage third "$work/parser.lam" --input '[255,28,10,1,99,108,97,109,112,0,8,1,109,105,110,0,15,17,3,12,1,109,97,120,0,15,2,9,14,11,0]')
if [[ $result != '[13,14,0,0,1,0,3,1,4,3,5,6,4,8,5,10,7,12,2,13]' ]]; then
    echo "Unexpected epilogue bounds $result" >&2
    exit 1
fi
result=$(run_stage third "$work/parser.lam" --input '[255,29,10,1,119,104,101,114,101,0,1,120,0,16,2,18,2,25,1,116,97,114,103,101,116,0,21,1,115,109,95,99,111,117,110,116,0,14,11,0]')
if [[ $result != '[13,13,0,0,1,0,7,1,9,2,8,4,8,6,12,5,12,3,10,8,12,7,13,11,2,12]' ]]; then
    echo "Unexpected tuning constraint $result" >&2
    exit 1
fi

result=$(run_stage third "$work/parser.lam" --input '[255,30,10,1,116,104,114,101,97,100,115,0,13,2,12,1,98,105,110,100,0,8,1,120,0,12,1,100,105,109,0,15,1,116,104,114,101,97,100,95,120,0,9,14,11,0]')
if [[ $result != '[14,15,0,0,1,0,3,1,7,3,4,5,6,7,7,7,5,9,7,11,8,12,2,14]' ]]; then
    echo "Unexpected tile transform $result" >&2
    exit 1
fi
result=$(run_stage third "$work/parser.lam" --input '[255,31,10,1,103,114,105,100,0,13,6,2,18,2,12,2,12,2,7,14,1,116,104,114,101,97,100,115,0,13,2,11,0]')
if [[ $result != '[14,17,0,0,1,0,3,1,10,3,11,4,12,7,11,8,12,9,11,10,12,11,9,11,3,13,11,15,12,16,2,16]' ]]; then
    echo "Unexpected launch geometry $result" >&2
    exit 1
fi

result=$(run_stage third "$work/parser.lam" --input '[255,33,8,1,116,105,108,101,0,15,8,2,12,2,12,2,9,9,0]')
if [[ $result != '[15,11,0,0,2,0,3,1,5,3,4,4,4,6,4,8,7,9,8,10]' ]]; then
    echo "Unexpected tile arguments $result" >&2
    exit 1
fi
result=$(run_stage third "$work/parser.lam" --input '[255,38,10,1,101,112,105,108,111,103,117,101,0,10,1,114,101,108,117,0,8,1,97,99,99,0,16,2,18,2,9,14,11,11,0]')
if [[ $result != '[15,14,0,0,2,0,3,1,4,2,7,5,5,7,5,9,9,8,9,6,20,3,21,12,22,13]' ]]; then
    echo "Unexpected tile epilogue $result" >&2
    exit 1
fi

result=$(run_stage third "$work/parser.lam" --input '[255,39,1,115,121,110,99,0,8,1,99,116,97,0,12,1,115,104,97,114,101,100,0,9,14,0]')
if [[ $result != '[16,7,0,0,8,0,31,2,32,4]' ]]; then
    echo "Unexpected block synchronization $result" >&2
    exit 1
fi
result=$(run_stage third "$work/parser.lam" --input '[255,41,1,111,117,116,0,6,2,7,15,2,14,0]')
if [[ $result != '[16,1,0,0,30,0]' ]]; then
    echo "Unexpected lane assignment $result" >&2
    exit 1
fi
result=$(run_stage third "$work/parser.lam" --input '[255,44,1,115,104,97,114,101,100,0,1,115,0,13,6,1,102,51,50,0,14,2,7,14,0]')
if [[ $result != '[16,9,0,0,3,0,5,1,7,3,9,4,10,6,13,7,22,8]' ]]; then
    echo "Unexpected shared array $result" >&2
    exit 1
fi

result=$(run_stage third "$work/parser.lam" --input '[255,45,1,120,0,6,1,105,0,7,16,2,18,2,14,0]')
if [[ $result != '[17,8,0,0,1,0,17,0,1,2,6,2,2,3,18,3,3,5,3,7,10,6,10,4,2,8]' ]]; then
    echo "Unexpected block precedence $result" >&2
    exit 1
fi
result=$(run_stage third "$work/parser.lam" --input '[255,45,1,118,101,99,95,108,111,97,100,0,25,1,102,51,50,120,52,0,27,8,1,120,0,12,1,110,0,9,21,1,122,0,1,97,115,0,1,102,51,50,0,14,0]')
if [[ $result != '[17,13,0,0,1,0,21,0,1,7,6,7,2,8,22,8,12,9,11,11,2,13]' ]]; then
    echo "Unexpected generic vector read $result" >&2
    exit 1
fi

result=$(run_stage third "$work/parser.lam" --input '[255,46,1,105,0,1,105,110,0,2,21,21,1,110,0,1,115,116,101,112,0,2,1,117,110,114,111,108,108,0,10,0]')
if [[ $result != '[18,10,0,0,31,0,1,2,3,2,2,3,1,5,6,5,2,6,33,6,1,7,3,7,2,8,35,8,37,9]' ]]; then
    echo "Unexpected loop header $result" >&2
    exit 1
fi
result=$(run_stage third "$work/parser.lam" --input '[255,48,1,120,0,10,1,114,101,116,117,114,110,0,14,11,1,101,108,115,101,0,0]')
if [[ $result != '[18,5,29,2,1,0,6,0,2,1,38,2]' ]]; then
    echo "Unexpected early return diagnostic $result" >&2
    exit 1
fi

result=$(run_stage third "$work/parser.lam" --input '[255,56,1,97,116,111,109,105,99,95,97,100,100,0,8,1,103,108,111,98,97,108,0,12,1,121,0,6,1,105,0,7,12,2,9,34,1,111,108,100,0,14,0]')
if [[ $result != '[19,14,0,0,31,0,33,2,34,4,1,6,6,6,2,7,1,9,3,9,2,10,37,12,38,13]' ]]; then
    echo "Unexpected atomic memory operation $result" >&2
    exit 1
fi
result=$(run_stage third "$work/parser.lam" --input '[255,59,1,97,115,121,110,99,95,99,111,112,121,0,8,1,115,0,6,2,7,12,1,120,0,6,1,105,0,7,12,0]')
if [[ $result != '[19,12,37,12,31,0,34,2,1,4,3,4,2,5,34,7,1,9,6,9,2,10,35,12]' ]]; then
    echo "Unexpected incomplete copy diagnostic $result" >&2
    exit 1
fi

# Parse a fragment declaration and resume a guarded matrix operation after its fast body.
result=$(run_stage third "$work/parser.lam" --input '[255,61,1,102,114,97,103,95,122,101,114,111,0,1,97,0,13,1,102,114,97,103,0,25,1,102,51,50,0,12,2,12,2,27,14,0]')
if [[ $result != '[20,12,0,0,31,0,32,1,32,5,33,7,33,9,42,11]' ]]; then
    echo "Unexpected fragment declaration $result" >&2
    exit 1
fi
result=$(run_stage third "$work/parser.lam" --input '[255,65,1,103,117,97,114,100,0,1,120,0,1,101,108,115,101,0,10,11,0]')
if [[ $result != '[20,4,0,0,40,0,1,1,6,1,2,2,41,3]' ]]; then
    echo "Unexpected matrix guard $result" >&2
    exit 1
fi

# Parse a shared tile type and a view with two positional extents.
result=$(run_stage third "$work/parser.lam" --input '[255,66,1,83,104,97,114,101,100,84,105,108,101,0,25,1,102,51,50,0,12,2,12,2,27,14,0]')
if [[ $result != '[21,9,0,0,31,0,32,2,33,4,33,6,38,8]' ]]; then
    echo "Unexpected shared tile $result" >&2
    exit 1
fi
result=$(run_stage third "$work/parser.lam" --input '[255,67,1,84,105,108,101,86,105,101,119,0,13,13,1,102,114,111,109,95,103,108,111,98,97,108,0,8,1,120,0,12,2,12,2,9,14,0]')
if [[ $result != '[21,12,0,0,31,0,32,3,32,5,1,7,3,7,2,8,1,9,3,9,2,10,38,11]' ]]; then
    echo "Unexpected tile view $result" >&2
    exit 1
fi

result=$(run_stage third "$work/parser.lam" --input '[255,72,1,102,0,8,1,120,0,12,9,14,0]')
if [[ $result != '[22,6,0,0,31,0,33,1,1,2,6,2,2,3,34,4,35,5]' ]]; then
    echo "Unexpected helper call $result" >&2
    exit 1
fi
result=$(run_stage third "$work/parser.lam" --input '[255,73,1,120,0,11,0]')
if [[ $result != '[22,2,0,0,1,0,6,0,2,1,37,1]' ]]; then
    echo "Unexpected helper tail $result" >&2
    exit 1
fi

# Formal x followed by { let y = x; y }. The first and last y share a binding.
result=$(run_stage third "$work/parser.lam" --input '[255,75,1,120,0,10,1,108,101,116,0,1,121,0,15,1,120,0,14,1,121,0,11,0]')
if [[ $result != '[23,1,8,3,3,5,0,7,3]' ]]; then
    echo "Unexpected inline bindings $result" >&2
    exit 1
fi

# A plain function in a block runs in the lane region. Its scalar argument
# needs a temporary and its buffer argument must alias an existing name.
result=$(run_stage third "$work/parser.lam" --input '[255,76,2,1,1,0,0,1,3,0,1,2,0]')
if [[ $result != '[24,0,0,3,1,2]' ]]; then
    echo "Unexpected inline plan $result" >&2
    exit 1
fi
result=$(run_stage third "$work/parser.lam" --input '[255,76,2,1,1,0,0,1,3,0,1,1,0]')
if [[ $result != '[24,5,1,0]' ]]; then
    echo "Expected an invalid reference for argument 1, got $result" >&2
    exit 1
fi

# Built-in fma takes three f32 parameters. The second request divides -7 by 2.
result=$(run_stage third "$work/parser.lam" --input '[255,77,0,0,102,109,97,0,102,51,50,0,102,51,50,0,102,51,50,0,102,51,50,0,0,0,0]')
if [[ $result != '[25,0,0]' ]]; then
    echo "Unexpected builtin signature decision $result" >&2
    exit 1
fi
result=$(run_stage third "$work/parser.lam" --input '[255,78,3,1,1,8,0,0,0,249,255,255,255,255,255,255,255,2,0,0,0,0,0,0,0]')
if [[ $result != '[25,0,1,253,255,255,255,255,255,255,255]' ]]; then
    echo "Unexpected signed quotient $result" >&2
    exit 1
fi

# Template equality accepts a dtype and a matching identifier. A false
# left operand of && must skip evaluation of the right operand.
result=$(run_stage third "$work/parser.lam" --input '[255,79,5,2,0,4,3,0,0,0,102,51,50,7,3,0,0,0,102,51,50]')
if [[ $result != '[26,0,2,1]' ]]; then
    echo "Unexpected template equality $result" >&2
    exit 1
fi
result=$(run_stage third "$work/parser.lam" --input '[255,79,7,1,0,2,1,0,0,0,0]')
if [[ $result != '[26,0,2,0]' ]]; then
    echo "Unexpected short-circuit result $result" >&2
    exit 1
fi

# Supply the first argument and take the second from its default.
result=$(run_stage third "$work/parser.lam" --input '[255,80,0,1,0,0,0,0,1]')
if [[ $result != '[27,0,1,2]' ]]; then
    echo "Unexpected generic argument sources $result" >&2
    exit 1
fi
# The inclusive range from -1 to zero crosses the sign boundary.
result=$(run_stage third "$work/parser.lam" --input '[255,80,3,0,1,255,255,255,255,255,255,255,255,0,0,0,0,0,0,0,0]')
if [[ $result != '[27,8,255,255,255,255,255,255,255,255,0,0,0,0,0,0,0,0]' ]]; then
    echo "Unexpected signed range $result" >&2
    exit 1
fi

# Scan {{ followed by {N} and }}. Only N belongs to the expression.
result=$(run_stage third "$work/parser.lam" --input '[255,81,0,123,123,123,78,125,125,125]')
if [[ $result != '[28,0,1,0,2,2,3,4,1,5,7]' ]]; then
    echo "Unexpected interpolation spans $result" >&2
    exit 1
fi
# Format a default export name from a template and a signed integer.
result=$(run_stage third "$work/parser.lam" --input '[255,81,2,3,1,0,0,0,120,1,8,0,0,0,51,0,0,0,0,0,0,0]')
if [[ $result != '[28,1,120,95,53,49]' ]]; then
    echo "Unexpected exported name $result" >&2
    exit 1
fi

# Resolve N in a scope containing N. The following string needs interpolation.
result=$(run_stage third "$work/parser.lam" --input '[255,82,0,1,0,0,0,1,78,0,1,78,0,4,0]')
if [[ $result != '[29,0,1,1,2,0]' ]]; then
    echo "Unexpected template substitutions $result" >&2
    exit 1
fi
# A true arm after a target-dependent arm becomes a braced else.
result=$(run_stage third "$work/parser.lam" --input '[255,82,2,0,1,1]')
if [[ $result != '[29,2,2]' ]]; then
    echo "Unexpected template branch $result" >&2
    exit 1
fi

# Codec C has method f with two parameters. Parameter w carries one companion,
# so C::f(w) needs it added after the first argument.
result=$(run_stage third "$work/parser.lam" --input '[255,83,2,1,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,2,0,0,0,1,0,0,0,1,67,0,1,67,0,1,102,0,1,119,0,1,67,0,1,67,0,13,13,1,102,0,8,1,119,0,9,0]')
if [[ $result != '[30,2,0,1,1,6,1,1,5,6]' ]]; then
    echo "Unexpected codec call $result" >&2
    exit 1
fi
# The documentation of an export replaces the first template attribute.
result=$(run_stage third "$work/parser.lam" --input '[255,83,0,1,5,6,1,100,111,99,0,7,1,107,101,114,110,101,108,0,1,107,0,25,1,84,0,13,1,100,116,121,112,101,0,27,8,9,0]')
if [[ $result != '[30,0,2,4,11,12,4,1]' ]]; then
    echo "Unexpected template parts $result" >&2
    exit 1
fi
# With N = 8, shapes [ceil_div(N, 3)] and [3] can be added. The result has the
# first shape, which is dimension 1 of the table.
result=$(run_stage third "$work/parser.lam" --input '[255,84,0,4,0,0,0,1,0,0,0,2,0,0,0,1,0,0,0,8,0,0,0,0,0,0,0,3,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,3,0,0,0,1,0,0,0,2,0,0,0,0,0,0,0,0,0,0,0,3,0,0,0,0,0,0,0,6,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,3,0,0,0,0,0,0,0,2,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,2,0,0,0,0,0,0,0,1,0,0,0,6,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,3,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,3,0,0,0,0,0,0,0,0,0,0,0]')
if [[ $result != '[31,0,0,0,0,0,0,1,1,1,1]' ]]; then
    echo "Unexpected graph types $result" >&2
    exit 1
fi
# Check neg(x) => x where rank(x) == 1. The call has the type of x.
result=$(run_stage third "$work/parser.lam" --input '[255,85,0,2,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,0,0,0,0,2,0,0,0,3,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,0,0,0,5,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,2,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0]')
if [[ $result != '[32,0,0,0,0,0,0,1,1,0]' ]]; then
    echo "Unexpected rewrite types $result" >&2
    exit 1
fi
# The constraint uses the declared name knob and the unknown property tmas.
result=$(run_stage third "$work/parser.lam" --input '[255,85,1,1,107,110,111,98,0,2,105,51,50,0,2,105,54,52,0,3,105,54,52,0,4,5,110,107,110,111,98,0,6,116,109,97,115,0,0]')
if [[ $result != '[32,1,6,0,0,0,0]' ]]; then
    echo "Unexpected tuning space check $result" >&2
    exit 1
fi
# Check map i in 0..n { y[i] = x[i]; }.
result=$(run_stage third "$work/parser.lam" --input '[255,86,0,6,0,0,0,0,0,0,0,2,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,3,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,4,0,0,0,0,0,0,0,0,0,0,0,2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,4,0,0,0,4,0,0,0,0,0,0,0,0,0,0,0,7,0,0,0,5,0,0,0,0,0,0,0,0,0,0,0,15,0,0,0,3,0,0,0,0,0,0,0,0,0,0,0,8,0,0,0,5,0,0,0,0,0,0,0,0,0,0,0,9,0,0,0,2,0,0,0,0,0,0,0,0,0,0,0,8,0,0,0,5,0,0,0,0,0,0,0,0,0,0,0]')
if [[ $result != '[33,0,0,0]' ]]; then
    echo "Unexpected scalar body check $result" >&2
    exit 1
fi
# The same body with x[grid_rows], which only a bound can read.
result=$(run_stage third "$work/parser.lam" --input '[255,86,0,6,0,0,0,0,0,0,0,2,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,3,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,4,0,0,0,0,0,0,0,0,0,0,0,2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,4,0,0,0,4,0,0,0,0,0,0,0,0,0,0,0,7,0,0,0,5,0,0,0,0,0,0,0,0,0,0,0,15,0,0,0,3,0,0,0,0,0,0,0,0,0,0,0,8,0,0,0,5,0,0,0,0,0,0,0,0,0,0,0,9,0,0,0,2,0,0,0,0,0,0,0,0,0,0,0,8,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]')
if [[ $result != '[33,0,5,9]' ]]; then
    echo "Unexpected scalar body issue $result" >&2
    exit 1
fi
# Check a scan with a linear recurrence and an epilogue.
result=$(run_stage third "$work/parser.lam" --input '[255,86,1,12,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,4,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,7,0,0,0,8,0,0,0,0,0,0,0,9,0,0,0,10,0,0,0,11,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,12,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,6,0,0,0,0,0,0,0,6,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,8,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,9,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,10,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,11,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,7,0,0,0,0,0,0,0,0,0,0,0,6,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,5,0,0,0,7,0,0,0,0,0,0,0,0,0,0,0,4,0,0,0,6,0,0,0,0,0,0,0,0,0,0,0]')
if [[ $result != '[35,1,0,0]' ]]; then
    echo "Unexpected scan check $result" >&2
    exit 1
fi
# The same scan without its decay buffer.
result=$(run_stage third "$work/parser.lam" --input '[255,86,1,12,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,4,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,7,0,0,0,8,0,0,0,0,0,0,0,0,0,0,0,10,0,0,0,11,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,12,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,6,0,0,0,0,0,0,0,6,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,8,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,9,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,10,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,11,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,7,0,0,0,0,0,0,0,0,0,0,0,6,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,5,0,0,0,7,0,0,0,0,0,0,0,0,0,0,0,4,0,0,0,6,0,0,0,0,0,0,0,0,0,0,0]')
if [[ $result != '[35,1,8,3]' ]]; then
    echo "Unexpected scan issue $result" >&2
    exit 1
fi
# Check a tiled matrix product with an epilogue.
result=$(run_stage third "$work/parser.lam" --input '[255,86,2,15,0,0,0,5,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,4,0,0,0,0,0,0,0,8,0,0,0,0,0,0,0,16,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,9,0,0,0,0,0,0,0,6,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,7,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,8,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,9,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,10,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,11,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,12,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,13,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,14,0,0,0,0,0,0,0,0,0,0,0,8,0,0,0,6,0,0,0,3,0,0,0,0,0,0,0,4,0,0,0,9,0,0,0,0,0,0,0,0,0,0,0,9,0,0,0,10,0,0,0,0,0,0,0,0,0,0,0,6,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0]')
if [[ $result != '[35,2,0,0]' ]]; then
    echo "Unexpected contraction check $result" >&2
    exit 1
fi
# The same product with no output rows.
result=$(run_stage third "$work/parser.lam" --input '[255,86,2,15,0,0,0,5,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,8,0,0,0,0,0,0,0,16,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,9,0,0,0,0,0,0,0,6,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,7,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,8,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,9,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,10,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,11,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,12,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,13,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,14,0,0,0,0,0,0,0,0,0,0,0,8,0,0,0,6,0,0,0,3,0,0,0,0,0,0,0,4,0,0,0,9,0,0,0,0,0,0,0,0,0,0,0,9,0,0,0,10,0,0,0,0,0,0,0,0,0,0,0,6,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0]')
if [[ $result != '[35,2,14,0]' ]]; then
    echo "Unexpected contraction issue $result" >&2
    exit 1
fi
# Check a tiled matrix product with fixed tiles.
result=$(run_stage third "$work/parser.lam" --input '[255,86,3,14,0,0,0,16,0,0,0,32,0,0,0,48,0,0,0,2,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,16,0,0,0,0,0,0,0,32,0,0,0,0,0,0,0,48,0,0,0,0,0,0,0,8,0,0,0,0,0,0,0,6,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,7,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,8,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,9,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,10,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,11,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,12,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,13,0,0,0,0,0,0,0,0,0,0,0,6,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,4,0,0,0,9,0,0,0,0,0,0,0,0,0,0,0]')
if [[ $result != '[35,3,0,0]' ]]; then
    echo "Unexpected tiled product check $result" >&2
    exit 1
fi
# The same product with no output rows.
result=$(run_stage third "$work/parser.lam" --input '[255,86,3,14,0,0,0,16,0,0,0,32,0,0,0,48,0,0,0,2,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,32,0,0,0,0,0,0,0,48,0,0,0,0,0,0,0,8,0,0,0,0,0,0,0,6,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,7,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,8,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,9,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,10,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,11,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,12,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,13,0,0,0,0,0,0,0,0,0,0,0,6,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,4,0,0,0,9,0,0,0,0,0,0,0,0,0,0,0]')
if [[ $result != '[35,3,25,0]' ]]; then
    echo "Unexpected tiled product issue $result" >&2
    exit 1
fi
# Check argmax from f32 to u32.
result=$(run_stage third "$work/parser.lam" --input '[255,86,4,1,0,0,0,1,0,0,0,13,0,0,0]')
if [[ $result != '[35,4,0,0]' ]]; then
    echo "Unexpected utility check $result" >&2
    exit 1
fi
# The same operation with bf16 input.
result=$(run_stage third "$work/parser.lam" --input '[255,86,4,1,0,0,0,2,0,0,0,13,0,0,0]')
if [[ $result != '[35,4,34,0]' ]]; then
    echo "Unexpected utility issue $result" >&2
    exit 1
fi
# Check an intrinsic kernel with one buffer and one scalar.
result=$(run_stage third "$work/parser.lam" --input '[255,86,5,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,4,0,0,0,2,0,0,0,1,0,0,0,1,0,0,0,3,0,0,0,1,0,0,0]')
if [[ $result != '[35,5,0,0]' ]]; then
    echo "Unexpected intrinsic check $result" >&2
    exit 1
fi
# The same kernel with an empty grid.
result=$(run_stage third "$work/parser.lam" --input '[255,86,5,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,4,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,3,0,0,0,1,0,0,0]')
if [[ $result != '[35,5,36,0]' ]]; then
    echo "Unexpected intrinsic issue $result" >&2
    exit 1
fi
# Check attention with 32 query heads and 4 cache heads.
result=$(run_stage third "$work/parser.lam" --input '[255,86,6,2,0,0,0,3,0,0,0,128,0,0,0,0,0,0,0,32,0,0,0,0,0,0,0,4,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0]')
if [[ $result != '[36,6,0,0]' ]]; then
    echo "Unexpected attention check $result" >&2
    exit 1
fi
# The same attention with 5 cache heads.
result=$(run_stage third "$work/parser.lam" --input '[255,86,6,2,0,0,0,3,0,0,0,128,0,0,0,0,0,0,0,32,0,0,0,0,0,0,0,5,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0]')
if [[ $result != '[36,6,43,0]' ]]; then
    echo "Unexpected attention issue $result" >&2
    exit 1
fi
# Check a router that selects 8 of 256 experts.
result=$(run_stage third "$work/parser.lam" --input '[255,86,7,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,8,0,0,0,0,0,0,0,0,8,0,0,0,0,0,0,0,2,0,0,0,0,0,0]')
if [[ $result != '[36,7,0,0]' ]]; then
    echo "Unexpected expert check $result" >&2
    exit 1
fi
# The same router with 513 experts.
result=$(run_stage third "$work/parser.lam" --input '[255,86,7,0,0,0,0,0,0,0,0,1,2,0,0,0,0,0,0,8,0,0,0,0,0,0,0,0,8,0,0,0,0,0,0,0,2,0,0,0,0,0,0]')
if [[ $result != '[36,7,48,0]' ]]; then
    echo "Unexpected expert issue $result" >&2
    exit 1
fi
# Check a schedule for Metal.
result=$(run_stage third "$work/parser.lam" --input '[255,86,8,10,0,0,0,0,1,0,0,1,0,0,0,1,0,0,0,1,0,0,0,64,0,0,0,1,0,0,0,1,0,0,0,16,0,0,0,1,0,0,0,0,0,0,0,2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,4,0,0,0,0,0,0]')
if [[ $result != '[36,8,0,0]' ]]; then
    echo "Unexpected schedule check $result" >&2
    exit 1
fi
# The same schedule with a CUDA matrix instruction.
result=$(run_stage third "$work/parser.lam" --input '[255,86,8,10,0,0,0,0,1,0,0,1,0,0,0,1,0,0,0,1,0,0,0,64,0,0,0,1,0,0,0,1,0,0,0,16,0,0,0,1,0,0,0,0,0,0,0,2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,9,0,0,0,0,0,0,0,0,0,0,0,0,4,0,0,0,0,0,0]')
if [[ $result != '[36,8,70,0]' ]]; then
    echo "Unexpected schedule issue $result" >&2
    exit 1
fi
# Check a block kernel with a uniform branch, a uniform loop and a lane branch.
result=$(run_stage third "$work/parser.lam" --input '[255,86,9,2,0,0,0,2,0,0,0,10,0,0,0,7,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,13,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,6,0,0,0,0,0,0,0,8,0,0,0,0,0,0,0,17,0,0,0,0,0,0,0,18,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,14,0,0,0,1,0,0,0,18,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,15,0,0,0,0,0,0,0,9,0,0,0,1,0,0,0,17,0,0,0,0,0,0,0,18,0,0,0,0,0,0,0]')
if [[ $result != '[37,9,0,0,0,0,0]' ]]; then
    echo "Unexpected uniformity check $result" >&2
    exit 1
fi
# An early return in a loop that depends on a value assigned later in its body.
result=$(run_stage third "$work/parser.lam" --input '[255,86,9,2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,14,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,11,0,0,0,0,0,0,0,2,0,0,0,10,0,0,0,8,0,0,0,1,0,0,0,18,0,0,0,0,0,0,0]')
if [[ $result != '[37,9,1,5,2,0,0]' ]]; then
    echo "Unexpected uniformity issue $result" >&2
    exit 1
fi
# Add flags to a barrier in a loop with an asynchronous copy and a reduction.
result=$(run_stage third "$work/parser.lam" --input '[255,86,10,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,6,0,0,0,0,0,0,0,11,0,0,0,0,0,0,0,3,0,0,0,0,0,0,0,4,0,0,0,0,0,0,0,5,0,0,0,0,0,0,0,8,0,0,0,37,0,0,0,9,0,0,0,0,0,0,0,14,0,0,0,0,0,0,0,10,0,0,0,0,0,0,0,2,0,0,0,0,0,0,0,13,0,0,0,0,0,0,0,14,0,0,0,0,0,0,0,12,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,14,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,7,0,0,0,0,0,0,0]')
if [[ $result != '[38,10,0,0,1,1]' ]]; then
    echo "Unexpected barrier plan $result" >&2
    exit 1
fi
# A read of shared memory before the copy has arrived.
result=$(run_stage third "$work/parser.lam" --input '[255,86,10,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,3,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0]')
if [[ $result != '[38,10,2,1]' ]]; then
    echo "Unexpected barrier issue $result" >&2
    exit 1
fi

# Lower a separate imported kernel directly with each rebuilt frontend.
cat > "$work/affine.lam" <<'LAM'
fn affine_add(a: &mut f32, b: f32) { a = a + b; }
fn affine_step(x: f32) -> f32 { let mut a = x * 2.0; affine_add(a, 1.0); a }
kernel affine(act x: f32, out y: f32, param n: u32) {
    schedule { threads: 64, tile: Tile<1, 1, 64>, }
    map i in 0..n { y[i] = affine_step(x[i]); }
    tune {
        threads in [32, 64, 128] default 64;
        where threads >= target.subgroup_size && threads % 32 == 0;
    }
}
LAM
printf '%s\n' 'mod affine;' > "$work/held_out.lam"
cat > "$work/project.lam" <<'LAM'
kernel project<T: dtype, comptime N: u32>() {
    schedule { threads: 128, tile: (16,16,16), load: cached_ca, }
    tiled_gemm(m=16, n=N, k=32, weight=T, tile=(16,16,16)) {
        epilogue { relu(acc + N) }
    }
}
export project<f16,32> as "project_{T}";
LAM
cat > "$work/exchange.lam" <<'LAM'
uniform fn exchange_sync() { sync(cta, shared); return; }
fn exchange_bias(i: u32) -> f32 { let v = f32(i & 3u); v * 2.0 }
comptime fn capacity(n: u32) -> u32 { (max(n, u32(!false)) + 7u) / 8u * 8u }
#[doc("{{lanes}} = {N}")]
kernel exchange<comptime N: u32, comptime Bias: fn(u32) -> f32 = exchange_bias>(act x: f32, out y: f32) {
    block {
        comptime if N == 32 {
            shared data: [f32; capacity(N)];
        } else {
            shared data: [f32; comptime(1 / 0)];
        }
        local scratch: [f32; 1];
        let i: u32 = tid_x();
        if_uniform (N > 0u) {
            exchange_sync();
        }
        lane_if (i < comptime(N)) {
            scratch[0u] = max(x[i] + Bias(i), 0.0);
            store<f32>(shared, data, i, scratch[0u], scope=disjoint);
        }
        sync(cta, shared);
        lane_if (i < N) { y[i] = data[i]; }
    }
    schedule { threads: N; }
}
for comptime lanes in 4..=4 { export exchange<lanes * 8> as exchange_f32; }
LAM
# The first expression must fail before the trailing unmatched brace.
cat > "$work/bad-export.lam" <<'LAM'
kernel invalid<comptime K: u32>(act x: f32, out y: f32) {}
export invalid<1> as "bad_{K / 0}{";
LAM
cp "$root/examples/tile_product.lam" "$work/tile_product.lam"
for stage in second third; do
    set -- --lexer-bytecode "$work/$stage-lexer.json" --parser-bytecode "$work/$stage-parser.json" \
        --verifier-bytecode "$work/$stage-verifier.json"
    if (( native )); then
        set -- "$@" --lowerer-bytecode "$work/$stage-lowerer.json"
    fi
    if "$cli" expand "$@" "$work/bad-export.lam" > "$work/rejected.lam" 2> "$work/$stage-error"; then
        echo "Stage $stage accepted an invalid export" >&2
        exit 1
    fi
    test ! -s "$work/rejected.lam"
    grep -Fq '2:1: ' "$work/$stage-error"
    grep -Fq 'comptime integer division by zero' "$work/$stage-error"
    "$cli" emit "$@" --keel "$work/held_out.lam" > "$work/$stage-affine.keel"
    "$cli" expand "$@" --kernel project_f16 "$work/project.lam" > "$work/$stage-project.lam"
    "$cli" symbols "$@" --path "$work/exchange.lam" --templates --json > "$work/$stage-symbols.json"
    "$cli" emit "$@" --arch cpu-neon --kernel project_f16 "$work/project.lam" > "$work/$stage-project.cc"
    "$cli" emit "$@" --arch cpu-neon --kernel exchange_f32 "$work/exchange.lam" > "$work/$stage-exchange.cc"
    "$cli" emit "$@" --keel "$work/tile_product.lam" > "$work/$stage-product.keel"
done
cmp "$work/second-error" "$work/third-error" >&2
# Formatting expands tile views to explicit operations. Both forms must lower identically.
"$cli" fmt "$@" "$work/tile_product.lam" > "$work/expanded.lam"
grep -q 'copy_tile<' "$work/expanded.lam"
"$cli" emit "$@" --keel "$work/expanded.lam" > "$work/expanded.keel"
grep -q 'func @tile_product(' "$work/third-product.keel"
cmp "$work/second-product.keel" "$work/third-product.keel" >&2
cmp "$work/expanded.keel" "$work/third-product.keel" >&2
grep -q 'func @affine(' "$work/third-affine.keel"
grep -q 'kernel project_f16' "$work/third-project.lam"
grep -q exchange_f32 "$work/third-symbols.json"
grep -q "{lanes} = 32" "$work/third-symbols.json"
cmp "$work/second-project.lam" "$work/third-project.lam" >&2
cmp "$work/second-symbols.json" "$work/third-symbols.json" >&2
grep -q project_f16 "$work/third-project.cc"
grep -q exchange_f32 "$work/third-exchange.cc"
cmp "$work/second-exchange.cc" "$work/third-exchange.cc" >&2
cmp "$work/second-project.cc" "$work/third-project.cc" >&2
cmp "$work/second-affine.keel" "$work/third-affine.keel" >&2

# Use the same third-stage frontend for the standard library.
stdlib=("$root"/stdlib/*.lam "$root"/stdlib/core/*.lam)
"$cli" check "$@" "${stdlib[@]}" > /dev/null
"$cli" fmt --check "$@" "${stdlib[@]}" > /dev/null

# Both paths must resolve to one definition, even with a string containing
# declaration-like text. The entry file has no function of its own.
printf '%s\n' 'mod dep;' 'import "dep.lam";' > "$work/root.lam"
printf '%s\n' 'prelude cpu shared { "mod absent;"; }' 'fn identity(x: f32) -> f32 { x }' > "$work/dep.lam"
"$cli" check "$@" "$work/root.lam" > /dev/null
cat "$work/third.json"
