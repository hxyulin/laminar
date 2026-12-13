#!/usr/bin/env bash
# Sync Laminar to a remote Linux GPU host and run a command there.
# Safe when the remote login shell is fish or lacks ~/.pixi/bin on non-interactive PATH.
#
# usage: scripts/remote.sh [--no-sync] [--pixi] [--pixi-manifest <path>] [--lock <lockfile>] <ssh-host> <remote-dir> <command...>
# example: scripts/remote.sh hxyulin_talos ~/dev/laminar cargo test --workspace
# example: scripts/remote.sh --pixi --lock /tmp/gpu.lock hxyulin_talos ~/dev/laminar nvcc --version
set -euo pipefail

mode=sync
use_pixi=0
pixi_manifest="${LAMINAR_PIXI_MANIFEST:-/home/hxyulin/dev/siphon-mirrors/bw-opt/pixi.toml}"
lockfile=""

while [ $# -gt 0 ]; do
    case "$1" in
        --no-sync)
            mode=no-sync
            shift
            ;;
        --pixi)
            use_pixi=1
            shift
            ;;
        --pixi-manifest)
            use_pixi=1
            pixi_manifest=${2:?--pixi-manifest requires a path}
            shift 2
            ;;
        --lock)
            lockfile=${2:?--lock requires a path}
            shift 2
            ;;
        -h|--help)
            sed -n '2,8p' "$0"
            exit 0
            ;;
        --)
            shift
            break
            ;;
        -*)
            echo "unknown option: $1" >&2
            sed -n '2,8p' "$0" >&2
            exit 2
            ;;
        *)
            break
            ;;
    esac
done

if [ $# -lt 3 ]; then
    sed -n '2,8p' "$0" >&2
    exit 2
fi

host=$1
dir=$2
shift 2
root=$(cd "$(dirname "$0")/.." && pwd)
quoted_dir=$(printf '%q' "$dir")

if [ "$mode" = sync ]; then
    # Refuse to rsync --delete into a remote Git checkout.
    # shellcheck disable=SC2087
    ssh -o BatchMode=yes "$host" 'bash -s' <<EOF
set -euo pipefail
dir=$quoted_dir
case "\$dir" in
    "~"/*) dir="\$HOME/\${dir#\~/}" ;;
    "~")   dir="\$HOME" ;;
esac
mkdir -p "\$dir"
if [ -e "\$dir/.git" ] || [ -L "\$dir/.git" ]; then
    echo "refusing to sync into a Git checkout: \$dir" >&2
    exit 2
fi
EOF
    rsync -az --delete \
        --exclude /target --exclude /.git --exclude /.venv --exclude __pycache__ --exclude '*.pyc' \
        "$root/" "$host:$dir/"
fi

env_exports=""
for var in CARGO_TARGET_DIR RUSTFLAGS LAMINAR_STDLIB_PATH SIPHON_JIT_DIR SIPHON_MODEL SIPHON_CUDA_ARCH; do
    if [ -n "${!var+x}" ]; then
        env_exports="${env_exports:+$env_exports; }export $var=$(printf %q "${!var}")"
    fi
done

quoted_cmd=$(printf '%q ' "$@")
if [ "$use_pixi" -eq 1 ]; then
    run_cmd="pixi run --manifest-path $(printf %q "$pixi_manifest") $quoted_cmd"
else
    run_cmd="$quoted_cmd"
fi

if [ -n "$lockfile" ]; then
    exec_line="exec flock $(printf %q "$lockfile") $run_cmd"
else
    exec_line="exec $run_cmd"
fi

# Always invoke via `bash -s` so remote fish/zsh login shells never break bash syntax.
# shellcheck disable=SC2087
ssh -o BatchMode=yes "$host" 'bash -s' <<EOF
set -euo pipefail
export PATH="\$HOME/.pixi/bin:\$HOME/.cargo/bin:\$PATH"
$env_exports
dir=$quoted_dir
case "\$dir" in
    "~"/*) dir="\$HOME/\${dir#\~/}" ;;
    "~")   dir="\$HOME" ;;
esac
cd "\$dir"
$exec_line
EOF
