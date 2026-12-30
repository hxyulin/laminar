# C programs and the Linux kernel

The default `laminar cc` command uses the same Keel revision as Laminar's CPU
backend. The [driver](../crates/laminar-cli/src/cc.rs) calls Keel's Rust
libraries in process for preprocessing, parsing, type checking, IR generation,
optimization, code generation and assembly. C enters Keel IR directly. It
does not pass through Laminar's tile scheduler or require a GPU.
The C implementation currently lives in Keel. The Laminar self-hosting
compiler remains a separate project.

## Try it

```sh
cargo build --locked --release -p laminar-cli
bin=$PWD/target/release/laminar
work=$(mktemp -d)
"$bin" cc examples/c/sum.c -o "$work/sum"
"$work/sum"                                    # 42
"$bin" cc -E examples/c/sum.c -o "$work/sum.i"
"$bin" cc --emit-ir "$work/sum.i"
"$bin" cc -c "$work/sum.i" -o "$work/sum.o"
"$bin" cc "$work/sum.o" -o "$work/from-object"
"$work/from-object"                            # 42
```

Pass several `.c`, `.i` or `.o` files to link a native program. Only object files
go to the host `cc` linker driver, which supplies the startup code and system
libraries. Use `-lm` to link libm. Compile one input at a time for `-c`, `-E`
or `--emit-ir`. A preprocessed `.i` file bypasses header and macro processing.

The native targets are `aarch64-apple-darwin`, `x86_64-unknown-linux-gnu` and
`aarch64-unknown-linux-gnu`. Cross-compilation ends at an object or text output.
Use `--sysroot` for target headers. A native macOS build locates the SDK with
`xcrun`. Use `-I`, `-D`, `--include` and `--macro-prefix-map` for additional
preprocessing inputs. `--freestanding` disables hosted library builtins and sets
`__STDC_HOSTED__` to zero. Use `--help` for the supported flags.
Building the CLI with `--no-default-features` omits the C command.

## Compare against Clang

Set `KEEL` to a trusted checkout of the revision in [Cargo.lock](../Cargo.lock)
(`5a94b8faa`). The [comparison script](../scripts/check-keel-c.py) compiles every
program under Keel's `crates/keel-c/tests/programs` with both drivers. It checks
stdout and exit status. Run it only on trusted programs.

```sh
python3 scripts/check-keel-c.py --keel "$KEEL" --laminar "$bin"
```

## Rebuild the minimal x86-64 Linux 6.12 kernel

Run this on x86-64 Linux. Use a fresh scratch directory, a trusted Linux
source tree and the same Keel checkout as above. Follow Keel's
`suite/integration/linux-kernel/README.md` for the reference toolchain,
archive checksum, Kbuild dependencies and QEMU. Set `LINUX` to the unpacked
Linux 6.12 source directory. Keep the source and generated headers unchanged
between capture and replay.

```sh
fixture=$KEEL/suite/integration/linux-kernel
work=$(mktemp -d)
python3 "$fixture/reference.py" --source "$LINUX" --out "$work/reference" --jobs 8
build=$work/reference/build
python3 "$fixture/audit.py" capture --source "$LINUX" --build "$build" \
  --out "$work/inputs.json"
python3 scripts/linux-cc.py --laminar "$bin" --source "$LINUX" \
  --build "$build" --manifest "$work/inputs.json" --fixture "$fixture" \
  --out "$work/laminar" --jobs 8
```

The [rebuild script](../scripts/linux-cc.py) checks the config and capture
hashes. It recovers header search paths, forced includes, defines and prefix
maps from Kbuild. It passes the original C sources to Laminar. The saved
`.i` files identify the inputs and check the capture. They supply no C code
to Laminar in this test.

The `--linux-kernel` profile selects the fixture's instruction permissions,
kernel code model, eight-byte stack alignment, scalar memory expansion and
Keel's full IR optimization pipeline. The size-only pipeline left unreachable
calls in memory-management code during linking. The `--linux-kernel=vdso`
profile builds position-independent objects. The script checks the linked
vDSO for dynamic relocations, regenerates the embedded C array with
`vdso2c` and compiles that array with Laminar.

The script preserves archive order and stops if any expected C object fails.
Kbuild still supplies host programs, generated inputs, assembly objects, and
boot and decompression stages. GNU binutils link the objects. Keel's packaging
and runtime scripts build the image and test it under QEMU with a separate
userspace fixture. This workflow supports the captured minimal configuration.
It does not implement arbitrary Kbuild flags, the complete Kbuild post-processing
pipeline or a general `make CC=laminar` invocation.

Inspect `objects.json`, `package/results.json`, `runtime/results.json` and
`runtime/boot.log` under the output directory. A successful boot requires
the filesystem, memory, process and final success markers in order and
QEMU exit status 33. The kernel image is `package/arch/x86/boot/bzImage`.

### Tested configuration

The initial run used the upstream 6.12 archive and Keel's minimal seed.
SMP, networking and modules were disabled. The reference build used GCC
14.3.0, GNU binutils 2.47 and QEMU 11.1.2. Keel's exact resolved config
check detected changes to tool version fields and `CONFIG_CC_CAN_LINK_STATIC=y`.
After comparing the configs, we used a separate scratch copy of the fixture
with the reviewed config and reran the reference build and boot.
Keep the original pin intact when investigating a different toolchain.

The resolved config SHA-256 was
`b166aea00b609585521e47d2251008ac35c2b5473bfc322698f57296b9a66faa`.
Laminar compiled all 484 captured kernel C inputs. Three produced the vDSO
and 481 went to the main link, including the regenerated vDSO array.
GNU ld warned about a load segment with read, write and execute permissions.
The reference image also contained such a segment. The QEMU smoke test covers
this fixture only. It does not certify a production kernel or exercise every
vDSO function.
