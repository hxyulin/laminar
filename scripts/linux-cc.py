#!/usr/bin/env python3
"""Rebuild the C objects of Keel's minimal Linux 6.12 fixture and boot in QEMU.

Use only trusted Kbuild trees and fixtures. The reference build provides host
tools, generated headers, assembly and boot code.
"""

import argparse
import concurrent.futures
import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unexpected Kbuild path {name!r}")
    return path


def source_args(row, source, build):
    """Recover the preprocessor inputs from a capture, without running shell text."""
    saved = row["command"].split(" ; ", 1)[0]
    args = shlex.split(saved.replace("<source>", str(source)).replace("<build>", str(build)))
    result = []
    inputs = []
    flags = iter(args[1:])
    for flag in flags:
        if flag in ("-I", "-D"):
            result.extend([flag, next(flags)])
        elif flag.startswith(("-I", "-D")):
            result.append(flag)
        elif flag == "-ffreestanding":
            result.append("--freestanding")
        elif flag == "-include":
            result.extend(["--include", next(flags)])
        elif flag.startswith("-fmacro-prefix-map="):
            result.append("--macro-prefix-map=" + flag.split("=", 1)[1])
        elif flag.startswith(("-U", "-isystem", "-imacros", "-iquote")):
            raise ValueError(f"unsupported preprocessor option {flag}")
        elif flag.endswith(".c"):
            inputs.append(flag)
    if len(inputs) != 1 or "-D__KERNEL__" not in result:
        raise ValueError(f"unexpected Kbuild command for {row['path']}")
    return [*result, *inputs]


VDSO = Path("arch/x86/entry/vdso")
VDSO_UNITS = [VDSO / (name + ".i") for name in ("vclock_gettime", "vgetcpu", "vgetrandom")]
IMAGE = VDSO / "vdso-image-64.i"


def make_vdso(build, out):
    """Link the position-independent objects before regenerating the embedded C array."""
    directory = out / VDSO
    reference = build / VDSO
    debug = directory / "vdso64.so.dbg"
    stripped = directory / "vdso64.so"
    subprocess.run(
        [
            "ld",
            "-o",
            debug,
            "-shared",
            "--hash-style=both",
            "--build-id=sha1",
            "--eh-frame-hdr",
            "-Bsymbolic",
            "-z",
            "noexecstack",
            "-m",
            "elf_x86_64",
            "-soname",
            "linux-vdso.so.1",
            "--no-undefined",
            "-z",
            "max-page-size=4096",
            "-T",
            reference / "vdso.lds",
            reference / "vdso-note.o",
            *(out / unit.with_suffix(".o") for unit in VDSO_UNITS),
            reference / "vgetrandom-chacha.o",
        ],
        check=True,
    )
    relocs = subprocess.check_output(["readelf", "-rW", debug], text=True)
    if any(" R_" in line and "_NONE " not in line for line in relocs.splitlines()):
        raise ValueError("vDSO still needs dynamic relocations")
    subprocess.run(["objcopy", "-S", "--remove-section", "__ex_table", debug, stripped], check=True)
    subprocess.run(
        [reference / "vdso2c", debug, stripped, out / IMAGE.with_suffix(".c")], check=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("laminar", "build", "manifest", "fixture", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True, help="Linux 6.12 source directory")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    cc, build, fixture, out = (
        p.resolve() for p in (args.laminar, args.build, args.fixture, args.out)
    )
    manifest = json.loads(args.manifest.read_text())
    pin = json.loads((fixture / "source.json").read_text())
    if pin["version"] != "6.12" or digest(args.source / "Makefile") != pin["makefile_sha256"]:
        parser.error("expected the Linux 6.12 source tree from the Keel fixture")
    config = digest(build / ".config")
    if (
        manifest["schema"] != 1
        or config != manifest["config_sha256"]
        or config != digest(fixture / "resolved.config")
    ):
        parser.error("capture, reference build and fixture must agree on the kernel config")
    units = {
        relative(r["path"]): r
        for r in manifest["inputs"]
        if r["kind"] == "c" and r["scope"] == "kernel64"
    }
    if not units or len(units) != manifest["counts"]["kernel64/c"]:
        parser.error("empty or inconsistent C capture")
    out.mkdir(parents=True, exist_ok=False)

    def compile_unit(item):
        path, row = item
        if path.suffix != ".i" or digest(build / path) != row["sha256"]:
            raise ValueError(f"stale or invalid C input {path}")
        obj = out / path.with_suffix(".o")
        obj.parent.mkdir(parents=True, exist_ok=True)
        inputs = source_args(row, args.source.resolve(), build)
        if path == IMAGE:
            inputs[-1] = out / IMAGE.with_suffix(".c")
        profile = "--linux-kernel=vdso" if path in VDSO_UNITS else "--linux-kernel"
        command = [cc, "cc", profile, "-c", *inputs, "-o", obj]
        result = subprocess.run(command, cwd=build, capture_output=True, timeout=180, check=False)
        if result.returncode:
            obj.with_suffix(".log").write_bytes(result.stdout + result.stderr)
            print(f"failed {path} ({result.returncode})", file=sys.stderr, flush=True)
            return None
        return digest(obj)

    objects = {}
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:

        def compile_group(paths):
            results = pool.map(compile_unit, ((p, units[p]) for p in paths))
            for path, result in zip(paths, results, strict=True):
                objects[str(path.with_suffix(".o"))] = result

        compile_group(VDSO_UNITS)
        if not all(objects.values()):
            raise SystemExit("failed to compile vDSO, see per-input logs")
        make_vdso(build, out)
        compile_group([p for p in units if p not in VDSO_UNITS])
    report = {"config": config, "compiler": digest(cc), "objects": objects}
    (out / "objects.json").write_text(json.dumps(report, indent=2) + "\n")
    passed = sum(bool(h) for h in objects.values())
    print(f"Compiled {passed}/{len(objects)} kernel C inputs", flush=True)
    if passed != len(objects):
        raise SystemExit("C compilation failed, see per-input logs")

    # Recreate each thin archive in original order. Only handwritten assembly
    # can come from the reference build. Never fill in failed C compilations.
    used = {"init/version-timestamp.o"}
    for archive in ("vmlinux.a", "lib/lib.a", "arch/x86/lib/lib.a"):
        names = subprocess.check_output(["ar", "t", archive], cwd=build, text=True).splitlines()
        members = []
        for name in names:
            path = relative(name)
            if name in objects:
                used.add(name)
            elif (build / path.with_suffix(".i")).exists() or not (
                build / path.with_suffix(".s")
            ).is_file():
                raise ValueError(f"unclassified archive input {name}")
            else:
                dest = out / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.symlink_to(build / path)
            members.append(path)
        subprocess.run(["ar", "crsT", archive, *members], cwd=out, check=True)

    vdso = {str(p.with_suffix(".o")) for p in VDSO_UNITS}
    if set(objects) != used | vdso:
        raise ValueError("unexpected set of kernel C objects")
    print(f"Supplying {len(used)} C objects to ld, including the rebuilt vDSO image.", flush=True)
    subprocess.run(
        [
            "ld",
            "-m",
            "elf_x86_64",
            "-z",
            "noexecstack",
            "-z",
            "max-page-size=0x200000",
            "-T",
            build / "arch/x86/kernel/vmlinux.lds",
            "-o",
            "vmlinux",
            "--whole-archive",
            "vmlinux.a",
            "init/version-timestamp.o",
            "--no-whole-archive",
            "--start-group",
            "lib/lib.a",
            "arch/x86/lib/lib.a",
            "--end-group",
        ],
        cwd=out,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            fixture / "package.py",
            "--reference-build",
            build,
            "--vmlinux",
            out / "vmlinux",
            "--out",
            out / "package",
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            fixture / "runtime.py",
            "--kernel",
            out / "package/arch/x86/boot/bzImage",
            "--out",
            out / "runtime",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
