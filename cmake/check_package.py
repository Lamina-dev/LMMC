#!/usr/bin/env python3
"""Build, relocate and exercise the owned mathematical SDK packages."""

import argparse
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile


PACKAGES = {
    "decimal": ("LMMCDecimal", "LMMCDecimal::decimal"),
    "numeric": ("LMMCNumeric", "LMMCNumeric::numeric"),
    "kernel": ("LMCASKernel", "LMCASKernel::kernel"),
}
FIRST_PARTY = re.compile(r"^(?:lib)?(?:lamina|lmcas|lmmc|lmmp)", re.IGNORECASE)
RETIRED = re.compile(r"^(?:lib)?(?:lmcas|lmmc)(?:[.\-]|$)|mpdec", re.IGNORECASE)


def run(command, *, capture=False, env=None, cwd=None):
    command = [str(value) for value in command]
    print("Running:", shlex.join(command), flush=True)
    result = subprocess.run(command, check=True, env=env, cwd=cwd, text=True,
                            stdout=subprocess.PIPE if capture else None,
                            stderr=subprocess.PIPE if capture else None)
    return result.stdout if capture else None


def cache_values(build):
    values = {}
    for line in (build / "CMakeCache.txt").read_text(encoding="utf-8").splitlines():
        match = re.match(r"([^/#][^:]*):[^=]+=(.*)", line)
        if match:
            values[match[1]] = match[2]
    return values


def configuration_arguments(cache, config):
    command = ["-G", cache["CMAKE_GENERATOR"], "-DCMAKE_BUILD_TYPE=" + config]
    for key, option in (("CMAKE_GENERATOR_PLATFORM", "-A"), ("CMAKE_GENERATOR_TOOLSET", "-T")):
        if cache.get(key):
            command.extend([option, cache[key]])
    settings = {
        "CMAKE_TOOLCHAIN_FILE", "CMAKE_MAKE_PROGRAM", "CMAKE_SYSROOT",
        "CMAKE_OSX_ARCHITECTURES", "CMAKE_OSX_SYSROOT", "CMAKE_OSX_DEPLOYMENT_TARGET",
        "CMAKE_MSVC_RUNTIME_LIBRARY", "CMAKE_CONFIGURATION_TYPES",
    }
    pattern = re.compile(r"CMAKE_(?:C|CXX)_(?:COMPILER|FLAGS(?:_[A-Z0-9_]+)?)"
                         r"|CMAKE_(?:EXE|SHARED|MODULE)_LINKER_FLAGS(?:_[A-Z0-9_]+)?")
    command.extend("-D" + key + "=" + value for key, value in sorted(cache.items())
                   if key in settings or pattern.fullmatch(key))
    return command


def clean_environment(prefix, cache, *, runtime=False):
    env = os.environ.copy()
    for key in ("LD_LIBRARY_PATH", "LD_PRELOAD", "DYLD_LIBRARY_PATH",
                "DYLD_FALLBACK_LIBRARY_PATH", "DYLD_INSERT_LIBRARIES",
                "CMAKE_PREFIX_PATH", "CMAKE_MODULE_PATH"):
        env.pop(key, None)
    if platform.system() == "Windows":
        directories = [prefix / "bin"]
        if not runtime:
            directories.append(Path(cache["CMAKE_CXX_COMPILER"]).parent)
        directories += [Path(os.environ["SystemRoot"]) / "System32", Path(os.environ["SystemRoot"])]
        env["PATH"] = os.pathsep.join(map(str, directories))
    return env


def runtime_closure(prefix, cache, forbidden, *, runtime=False, arch=None):
    system = platform.system()
    binaries = [p for p in prefix.rglob("*") if p.is_file() and not p.is_symlink()
                and (p.suffix.lower() in {".dll", ".exe", ".dylib"} or ".so" in p.name
                     or (p.parent.name == "bin" and p.suffix == ""))]
    if not binaries:
        raise ValueError("No installed runtime binaries")
    installed = {p.name.lower(): p for p in binaries}
    env = clean_environment(prefix, cache, runtime=runtime)
    result = {}
    for binary in binaries:
        if system == "Windows":
            text = run([cache.get("CMAKE_OBJDUMP", "objdump"), "-p", binary], capture=True)
            dependencies = re.findall(r"DLL Name:\s*(\S+)", text)
            for dependency in dependencies:
                if dependency.lower() in installed:
                    continue
                if FIRST_PARTY.match(dependency):
                    raise ValueError("Missing installed dependency: " + dependency)
                if dependency.lower().startswith(("api-ms-win-", "ext-ms-win-")):
                    continue
                if not any((Path(p) / dependency).is_file() for p in env["PATH"].split(os.pathsep)):
                    raise ValueError("Unresolved PE dependency: " + dependency)
        elif system == "Darwin":
            if arch and run(["lipo", "-archs", binary], capture=True).strip() != arch:
                raise ValueError("Installed architecture mismatch: " + str(binary))
            text = run([cache.get("CMAKE_OTOOL", "otool"), "-L", binary], capture=True)
            dependencies = [line.strip().split(" (", 1)[0] for line in text.splitlines()[1:]]
            if binary.suffix == ".dylib":
                identity = run([cache.get("CMAKE_OTOOL", "otool"), "-D", binary], capture=True).splitlines()[1:]
                if (len(identity) != 1 or not identity[0].startswith("@rpath/")
                        or (binary.parent / identity[0].removeprefix("@rpath/")).resolve() != binary.resolve()):
                    raise ValueError("Non-relocatable Mach-O identity: " + str(identity))
                dependencies = [name for name in dependencies if name != identity[0]]
            load = run([cache.get("CMAKE_OTOOL", "otool"), "-l", binary], capture=True)
            rpaths = re.findall(r"cmd LC_RPATH\s+cmdsize \d+\s+path (\S+)", load)
            for dependency in dependencies:
                if dependency.startswith(("/usr/lib/", "/System/Library/")):
                    continue
                candidates = []
                if dependency.startswith("@rpath/"):
                    for rpath in rpaths:
                        base = rpath.replace("@loader_path", str(binary.parent))
                        base = base.replace("@executable_path", str(prefix / "bin"))
                        candidates.append(Path(base) / dependency.removeprefix("@rpath/"))
                elif dependency.startswith("@loader_path/"):
                    candidates.append(binary.parent / dependency.removeprefix("@loader_path/"))
                if not any(p.is_file() and p.resolve().is_relative_to(prefix) for p in candidates):
                    raise ValueError("Unresolved or absolute Mach-O dependency: " + dependency)
            text += load
        else:
            text = run([cache.get("CMAKE_OBJDUMP", "objdump"), "-p", binary], capture=True)
            dependencies = re.findall(r"^\s*NEEDED\s+(\S+)", text, re.MULTILINE)
            resolved = run(["ldd", binary], capture=True, env=env)
            if "not found" in resolved:
                raise ValueError("Unresolved ELF dependencies:\n" + resolved)
            for line in resolved.splitlines():
                match = re.match(r"\s*(\S+)\s+=>\s+(\S+)", line)
                if not match:
                    continue
                path = Path(match[2]).resolve()
                if path.is_relative_to(prefix):
                    continue
                if FIRST_PARTY.match(match[1]):
                    raise ValueError("First-party dependency escaped installed prefix: " + line)
                if not any(path.is_relative_to(root) for root in
                           (Path("/lib").resolve(), Path("/lib64").resolve(), Path("/usr/lib"), Path("/usr/lib64"))):
                    raise ValueError("Non-system ELF dependency escaped installed prefix: " + line)
            text += resolved
        if any(RETIRED.search(Path(name).name) for name in dependencies):
            raise ValueError("Retired mathematical runtime dependency: " + str(dependencies))
        for root in forbidden:
            if str(root) in text or root.as_posix() in text:
                raise ValueError("Runtime exposes a producer path: " + str(binary))
        result[str(binary.relative_to(prefix))] = dependencies
    return result


def check_symbols(library, manifest, cache, *, kernel=False, shared=True):
    system = platform.system()
    if shared and system == "Windows":
        dump = run([cache["CMAKE_OBJDUMP"], "-p", library], capture=True)
        if "[Ordinal/Name Pointer] Table" in dump:
            marker = "[Ordinal/Name Pointer] Table"
            pattern = r"^\s*\[\s*\d+\]\s+(?:\+base\[\s*\d+\]\s+[0-9a-fA-F]+\s+)?(\S+)\s*$"
        elif "Export Table:" in dump:
            marker = "Export Table:"
            pattern = r"^\s*\d+\s+0x[0-9a-fA-F]+\s+(\S+)\s*$"
        else:
            raise ValueError("Missing PE export table: " + str(library))
        table = dump.split(marker, 1)[1].split("\n\n", 1)[0]
        names = {m[1] for line in table.splitlines() if (m := re.match(pattern, line))}
    else:
        flags = ["-g", "-U", "-P"] if system == "Darwin" else ["-g", "--defined-only", "-P"]
        if shared and system != "Darwin":
            flags.insert(0, "-D")
        lines = run([cache["CMAKE_NM"], *flags, library], capture=True).splitlines()
        names = {fields[0] for line in lines if len(fields := line.split()) >= 2
                 and len(fields[1]) == 1 and fields[1].isalpha()}
        if system == "Darwin":
            names = {name.removeprefix("_") for name in names}
    entries = manifest.read_text(encoding="utf-8").splitlines()
    expected = set(entries)
    overloads = {}
    metadata, missing_metadata = set(), set()
    linker_exports = sorted(names)
    if kernel:
        expected_counts = {name: int(count) for name, count in (line.split() for line in entries)}
        if len(expected_counts) != len(entries) or any(count < 1 for count in expected_counts.values()):
            raise ValueError("Manifest must contain unique identities and positive counts: " + str(manifest))
        expected = expected_counts.keys()
        tool = shutil.which("c++filt", path=str(Path(cache["CMAKE_CXX_COMPILER"]).parent)) or shutil.which("c++filt")
        if not tool:
            raise ValueError("Missing C++ demangler")
        # Darwin's linker prefix was removed above; preserve the Itanium underscore.
        output = subprocess.run([tool, "-n"], input="\n".join(linker_exports) + "\n", text=True,
                                check=True, stdout=subprocess.PIPE).stdout.splitlines()
        if len(output) != len(linker_exports):
            raise ValueError("Demangler output count differs from linker exports")
        linker_exports = dict(zip(linker_exports, output))
        allowed_metadata = ({"typeinfo for lmcas::Failure", "typeinfo name for lmcas::Failure"}
                            if shared and system != "Windows" else set())
        # Apple ARM64 uses hidden, non-unique RTTI with name-based comparison.
        expected_metadata = allowed_metadata if system != "Darwin" else set()
        metadata = allowed_metadata.intersection(output)
        missing_metadata = expected_metadata - metadata
        signatures = {}
        for name in output:
            if name in metadata:
                continue
            identity = re.sub(r"\[abi:[^]]+\]", "", name.split("(", 1)[0])
            signatures.setdefault(identity, set()).add(name)
        names = signatures.keys()
        # Static archives also contain private/inline overloads. Only shared
        # exports are an exact allowlist; static checks retain required minima.
        overloads = {
            name: dict(expected=expected_counts[name], actual=len(signatures[name]))
            for name in sorted(expected & names)
            if (len(signatures[name]) != expected_counts[name] if shared
                else len(signatures[name]) < expected_counts[name])}
    missing, unexpected = expected - names, names - expected if shared else set()
    if not expected or missing or unexpected or overloads or missing_metadata:
        raise ValueError("SDK exports differ: " + json.dumps(dict(
            library=str(library), missing=sorted(missing), unexpected=sorted(unexpected),
            overloads=overloads, metadata_missing=sorted(missing_metadata), exports=linker_exports)))
    return dict(required=len(expected), actual=len(names), shared=shared, exports=linker_exports,
                metadata=sorted(metadata))


def configure_consumer(args, sources, cache, prefix, work):
    source, build = work / "consumer-source", work / "consumer-build"
    source.mkdir()
    shutil.copy2(Path(__file__).with_name("PackageConsumerChecks.cmake"), source)
    projects = ["decimal"] + (["numeric"] if args.project in {"numeric", "kernel"} else [])
    if args.project == "kernel":
        projects.append("kernel")
    lines = ["cmake_minimum_required(VERSION 3.26)", "project(SDKConsumer LANGUAGES C CXX)",
             "set(CMAKE_C_STANDARD 11)", "set(CMAKE_C_STANDARD_REQUIRED ON)", "set(CMAKE_C_EXTENSIONS OFF)",
             "set(CMAKE_CXX_STANDARD 17)", "set(CMAKE_CXX_STANDARD_REQUIRED ON)", "set(CMAKE_CXX_EXTENSIONS OFF)",
             'include("${CMAKE_CURRENT_SOURCE_DIR}/PackageConsumerChecks.cmake")']
    targets = ["LMMCDecimal::liblmmp"]
    executables = []
    for project in projects:
        package, target = PACKAGES[project]
        lines.append(f"find_package({package} CONFIG REQUIRED)")
        fixture = source / project
        tests = sources[project] / ("tests" if project == "kernel" else f"tests/{project}")
        shutil.copytree(tests / "package_consumer", fixture)
        lines.append(f"add_subdirectory({project})")
        targets.append(target)
        executables.append(project + "_consumer")
    expected_headers = set()
    for project in projects:
        include = sources[project] / "include"
        pattern = "lmcas/*.hpp" if project == "kernel" else f"lmmc/{project}*.h"
        headers = include.rglob("*") if project == "kernel" else include.glob(pattern)
        expected_headers.update(path.relative_to(include).as_posix()
                                for path in headers if path.is_file())
        target = PACKAGES[project][1]
        languages = "CXX" if project == "kernel" else "C CXX"
        lines.append(f'package_check_headers({target} "{prefix.as_posix()}/include" "{pattern}" {languages})')
        option = {"kernel": "LMCAS_KERNEL_BUILD_SHARED", "numeric": "LMMC_NUMERIC_BUILD_SHARED",
                  "decimal": "LMMC_DECIMAL_BUILD_SHARED"}[project]
        if cache.get(option, "ON").upper() in {"OFF", "FALSE", "0", "NO"}:
            # Linking the real fixture into a DSO verifies static SDK PIC closure.
            extension = "cpp" if project == "kernel" else "c"
            lines += [f"add_library(pic_{project} SHARED {project}/main.{extension})",
                      f"target_link_libraries(pic_{project} PRIVATE {target})"]
    installed_headers = {path.relative_to(prefix / "include").as_posix()
                         for path in (prefix / "include").rglob("*") if path.is_file()}
    if installed_headers != expected_headers:
        raise ValueError("SDK header set differs: " + json.dumps(dict(
            missing=sorted(expected_headers - installed_headers),
            unexpected=sorted(installed_headers - expected_headers))))
    lines.extend(f'package_check_target({target} "")' for target in targets)
    records = [f'{target}|$<TARGET_FILE:{target}>|$<TARGET_PROPERTY:{target},TYPE>' for target in targets]
    records += [f'{name}|$<TARGET_FILE:{name}>|EXECUTABLE' for name in executables]
    lines.append('file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/targets-$<CONFIG>.txt" CONTENT "' +
                 "\\n".join(records) + '\\n")')
    (source / "CMakeLists.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    run(["cmake", "-S", source, "-B", build, *configuration_arguments(cache, args.config),
         "-DCMAKE_PREFIX_PATH=" + str(prefix), "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
         "-DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF", "-DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF"])
    run(["cmake", "--build", build, "--config", args.config, "--parallel", args.parallel])
    records = {}
    for line in (build / f"targets-{args.config}.txt").read_text(encoding="utf-8").splitlines():
        name, file, kind = line.split("|")
        path = Path(file).resolve()
        if kind != "EXECUTABLE" and not path.is_relative_to(prefix):
            raise ValueError("Imported target escaped installed prefix: " + file)
        records[name] = dict(file=file, type=kind)
    return records, build


def verify(args):
    lmmc = Path(__file__).resolve().parent.parent
    sources = dict(decimal=lmmc, numeric=lmmc, kernel=lmmc.parent)
    cache = cache_values(args.build_dir)
    producer = Path(cache["CMAKE_HOME_DIRECTORY"]).resolve()
    allowed_producers = {sources[args.project]}
    if args.project in {"decimal", "numeric"}:
        allowed_producers = {lmmc / "src" / args.project}
        if args.project == "numeric":
            allowed_producers.add(lmmc)
    if producer not in allowed_producers:
        raise ValueError("--project must match the producer source directory")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.work_dir / "package_report.json"
    if report_path.exists():
        raise ValueError("Report already exists; choose a fresh work directory")
    report = dict(passed=False, project=args.project)
    try:
        with tempfile.TemporaryDirectory(prefix="verification-", dir=args.work_dir) as temporary:
            work = Path(temporary)
            original, prefix = work / "original", work / "relocated"
            run(["cmake", "--build", args.build_dir, "--config", args.config, "--parallel", args.parallel])
            run(["cmake", "--install", args.build_dir, "--config", args.config, "--prefix", original])
            original.rename(prefix)
            forbidden = (producer, args.build_dir, original)
            for path in prefix.rglob("*.cmake"):
                text = path.read_text(encoding="utf-8")
                if any(str(root) in text or root.as_posix() in text for root in forbidden):
                    raise ValueError("Installed CMake file exposes producer path: " + str(path))
            for path in prefix.rglob("*"):
                if re.search(r"(^|/)(lib)?(gtest|gmock|rapidcheck|cmocka)([/_.-]|$)",
                             path.relative_to(prefix).as_posix(), re.IGNORECASE):
                    raise ValueError("Test dependency was installed: " + str(path))
                if path.name in {"LMCASConfig.cmake", "LMMCConfig.cmake", "symbolic.hpp", "lmmc.h"}:
                    raise ValueError("Retired SDK was installed: " + str(path))
            records, consumer = configure_consumer(args, sources, cache, prefix, work)
            report["targets"] = records
            report["abi"] = {}
            for project, (_, target) in PACKAGES.items():
                if target in records:
                    record = records[target]
                    report["abi"][target] = check_symbols(Path(record["file"]),
                        sources[project] / "cmake" /
                        ("" if project == "kernel" else project) / "public_symbols.txt", cache,
                        kernel=project == "kernel", shared=record["type"] == "SHARED_LIBRARY")
            report["dependencies"] = runtime_closure(prefix, cache, forbidden, arch=args.arch)
            commands = (consumer / "compile_commands.json").read_text(encoding="utf-8")
            if any(str(root) in commands or root.as_posix() in commands for root in forbidden):
                raise ValueError("Consumer compilation uses producer paths")
            env = clean_environment(prefix, cache)
            for record in records.values():
                if record["type"] == "EXECUTABLE":
                    run([record["file"]], env=env, cwd=work)
            report["passed"] = True
    finally:
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Package verification passed:", report_path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", choices=tuple(PACKAGES))
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--runtime-prefix", type=Path)
    parser.add_argument("--arch")
    parser.add_argument("--config", default="Release")
    parser.add_argument("--parallel", type=int, default=2)
    args = parser.parse_args()
    try:
        if args.runtime_prefix:
            if not args.build_dir:
                parser.error("--build-dir is required with --runtime-prefix")
            runtime_closure(args.runtime_prefix.resolve(), cache_values(args.build_dir),
                            (args.build_dir.resolve(),), runtime=True, arch=args.arch)
        else:
            if not args.project or not args.build_dir or not args.work_dir:
                parser.error("--project, --build-dir and --work-dir are required")
            args.build_dir, args.work_dir = args.build_dir.resolve(), args.work_dir.resolve()
            verify(args)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print("Package verification failed:", error, file=sys.stderr)
        if isinstance(error, subprocess.CalledProcessError):
            print(error.stdout or "", error.stderr or "", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
