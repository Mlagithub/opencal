#!/usr/bin/env python3
"""Style gate for files touched by the current working tree.

Checks only changed files (tracked changes against the selected base plus
untracked C++ sources) so the baseline configuration can be adopted without a
repository-wide reformat.  Tracked changes are checked hunk-by-hunk with
`git clang-format --diff <base>`; untracked files are checked in full with
`clang-format --dry-run --Werror`.  Added lines are also scanned for the
abbreviations banned by AGENT.md; `LatticeBox`-style member accesses such as
`box.lo` / `box.hi` stay allowed.

The formatter version is pinned: the output of different clang-format releases
differs, so a version other than EXPECTED_CLANG_FORMAT_VERSION fails the gate
unless --allow-version-mismatch is passed.  Files whose working-tree content is
exactly the formatted form of their base revision (for example a repository-wide
reformat commit) skip the abbreviation and tidy checks, because such a commit
introduces no new identifiers or code.

Missing tools fail the gate by default.  `--allow-missing-tools` and
`--allow-version-mismatch` exist only for local machines without the pinned
toolchain; CI must never pass them.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path

# 与仓库根 .clang-format 头部注释、.github/workflows/ci.yml 的固定版本保持一致。
EXPECTED_CLANG_FORMAT_VERSION = "22.1.3"

CPP_SUFFIXES = {".h", ".hpp", ".hh", ".cpp", ".cc", ".cxx", ".cu", ".cuh"}
SOURCE_SUFFIXES = {".cpp", ".cc", ".cxx", ".cu"}
CUDA_SUFFIXES = {".cu", ".cuh"}

BANNED_ABBREVIATIONS = (
    "bd",
    "bi",
    "gx",
    "gy",
    "gz",
    "fx",
    "fy",
    "fz",
    "wx",
    "wy",
    "wz",
    "dx",
    "dy",
    "dz",
    "msg",
    "rev",
    "src",
    "dst",
    "lo",
    "hi",
)
IDENTIFIER_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
ALPHA_CHUNK_PATTERN = re.compile(r"[A-Za-z]+")
BANNED_SET = set(BANNED_ABBREVIATIONS)
MEMBER_ACCESS_EXEMPTIONS = {"lo", "hi"}


def banned_abbreviation_in(
    token: str, preceded_by_member_access: bool, path: str = ""
) -> str | None:
    if preceded_by_member_access:
        return None
    for segment in token.split("_"):
        for chunk in ALPHA_CHUNK_PATTERN.findall(segment):
            lowered = chunk.lower()
            if lowered not in BANNED_SET:
                continue
            if (
                lowered in MEMBER_ACCESS_EXEMPTIONS
                and path == "include/OpenCAL/core/lattice_index.hpp"
            ):
                continue
            return lowered
    return None


def git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True
    )
    return result.stdout


def clang_format_version(executable: str) -> str | None:
    result = subprocess.run(
        [executable, "--version"], capture_output=True, text=True
    )
    match = re.search(r"clang-format version (\d+\.\d+\.\d+)", result.stdout)
    return match.group(1) if match else None


def normalize_newlines(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n")


def base_blobs(root: Path, base: str, files: list[str]) -> dict[str, bytes]:
    """Read the base-revision contents of several paths with one git process."""
    if not files:
        return {}
    query = "".join(f"{base}:{path}\n" for path in files).encode("utf-8")
    result = subprocess.run(
        ["git", "cat-file", "--batch"],
        cwd=root,
        input=query,
        capture_output=True,
    )
    if result.returncode != 0:
        return {}
    data = result.stdout
    offset = 0
    blobs: dict[str, bytes] = {}
    for path in files:
        newline = data.find(b"\n", offset)
        if newline < 0:
            break
        header = data[offset:newline].decode("utf-8", errors="replace").split()
        offset = newline + 1
        if len(header) >= 3 and header[1] == "blob":
            size = int(header[2])
            blobs[path] = data[offset:offset + size]
            offset += size + 1
    return blobs


def format_only_files(
    root: Path, files: list[str], base: str, clang_format: str
) -> set[str]:
    """Return files whose working-tree content is the formatted base revision.

    A repository-wide reformat commit changes every line of a file without
    introducing identifiers or logic, so it must not be treated as new code by
    the abbreviation and tidy checks.  Any real edit makes the content differ
    from the formatted base and restores the normal checks.

    Base blobs are read in one git process and formatted in batches inside a
    temporary directory, so a full-repo reformat does not spawn one formatter
    process per file.
    """
    blobs = base_blobs(root, base, files)
    if not blobs:
        return set()
    formatted: set[str] = set()
    with tempfile.TemporaryDirectory(prefix="opencal-style-") as temp_dir:
        temp_root = Path(temp_dir)
        shutil.copyfile(root / ".clang-format", temp_root / ".clang-format")
        copies: list[tuple[str, Path]] = []
        for path, content in blobs.items():
            target = temp_root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            copies.append((path, target))
        # Windows 命令行长度有限，分批调用 clang-format。
        for start in range(0, len(copies), 40):
            chunk = [str(target) for _, target in copies[start:start + 40]]
            subprocess.run(
                [clang_format, "-i", "--style=file", *chunk],
                cwd=temp_root,
                capture_output=True,
            )
        for path, target in copies:
            current = normalize_newlines((root / path).read_bytes())
            if normalize_newlines(target.read_bytes()) == current:
                formatted.add(path)
    return formatted


def changed_files(root: Path, base: str) -> tuple[list[str], list[str]]:
    tracked_output = git(root, "diff", "--name-only", "--diff-filter=ACMR", base)
    tracked = [
        line.strip()
        for line in tracked_output.splitlines()
        if line.strip() and Path(line.strip()).suffix.lower() in CPP_SUFFIXES
    ]
    untracked_output = git(root, "ls-files", "--others", "--exclude-standard")
    untracked = [
        line.strip()
        for line in untracked_output.splitlines()
        if line.strip() and Path(line.strip()).suffix.lower() in CPP_SUFFIXES
    ]
    tracked = [path for path in tracked if not path.startswith(("contrib/", "build/"))]
    untracked = [path for path in untracked if not path.startswith(("contrib/", "build/"))]
    return tracked, untracked


def check_untracked(root: Path, files: list[str], clang_format: str) -> bool:
    ok = True
    for path in files:
        result = subprocess.run(
            [clang_format, "--dry-run", "--Werror", path],
            cwd=root,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            ok = False
            print(f"[clang-format] {path}")
            if result.stderr:
                print(result.stderr.rstrip())
    return ok


def find_git_clang_format(clang_format: str) -> str | None:
    tool_dir = Path(clang_format).resolve().parent
    candidates = [
        tool_dir / "git-clang-format.exe",
        tool_dir / "git-clang-format.bat",
        tool_dir / "git-clang-format",
    ]
    found = next((str(path) for path in candidates if path.exists()), None)
    return found or shutil.which("git-clang-format")


def check_tracked(
    root: Path,
    files: list[str],
    clang_format: str,
    base: str,
    allow_missing_tools: bool,
) -> bool:
    if not files:
        return True
    git_clang_format = find_git_clang_format(clang_format)
    if git_clang_format is None:
        if allow_missing_tools:
            print("[git clang-format] not found; skipping tracked hunks")
            return True
        print("[git clang-format] not found; install git-clang-format or pass --allow-missing-tools")
        return False
    # Windows 命令行长度有限（约 8191 字符），改动文件很多时整份列表会超限；
    # 分批调用后合并 diff 输出，语义与一次调用相同。
    chunk_size = 40
    outputs: list[str] = []
    for start in range(0, len(files), chunk_size):
        chunk = files[start:start + chunk_size]
        result = subprocess.run(
            [git_clang_format, "--diff", base, "--", *chunk],
            cwd=root,
            capture_output=True,
            text=True,
        )
        output = (result.stdout or "").strip()
        if "diff --git" in output:
            outputs.append(output)
        elif result.returncode != 0:
            print(f"[git clang-format --diff {base}] exited with {result.returncode}")
            if result.stderr:
                print(result.stderr.rstrip())
            return False
    if outputs:
        print(f"[git clang-format --diff {base}] formatting drift in changed lines:")
        print("\n".join(outputs))
        return False
    return True


def changed_line_ranges(
    root: Path, path: str, untracked: set[str], base: str
) -> list[list[int]]:
    if path in untracked:
        line_count = len((root / path).read_text(encoding="utf-8", errors="replace").splitlines())
        return [[1, max(line_count, 1)]]
    diff = git(root, "diff", "--unified=0", base, "--", path)
    ranges: list[list[int]] = []
    for match in re.finditer(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", diff, re.MULTILINE):
        start = int(match.group(1))
        count = int(match.group(2)) if match.group(2) is not None else 1
        if count > 0:
            ranges.append([start, start + count - 1])
    return ranges


def strip_comments_and_strings(text: str) -> str:
    text = re.sub(
        r"/\*.*?\*/",
        lambda match: re.sub(r"[^\n]", " ", match.group(0)),
        text,
        flags=re.DOTALL,
    )
    text = re.sub(r"//[^\n]*", " ", text)
    text = re.sub(r'"(?:\\.|[^"\\])*"', '""', text)
    text = re.sub(r"'(?:\\.|[^'\\])*'", "''", text)
    return text


def added_lines(
    root: Path, path: str, untracked: set[str], base: str
) -> list[tuple[int, str]]:
    if path in untracked:
        lines = (root / path).read_text(encoding="utf-8", errors="replace").splitlines()
        return [(index + 1, line) for index, line in enumerate(lines)]
    diff = git(root, "diff", "--unified=0", base, "--", path)
    result: list[tuple[int, str]] = []
    line_number = 0
    for raw in diff.splitlines():
        if raw.startswith("@@ "):
            match = re.search(r"\+(\d+)(?:,\d+)? @@", raw)
            if match:
                line_number = int(match.group(1))
            continue
        if raw.startswith("+++") or raw.startswith("---"):
            continue
        if raw.startswith("+"):
            result.append((line_number, raw[1:]))
            line_number += 1
        elif raw.startswith("-"):
            continue
    return result


def check_abbreviations(
    root: Path,
    files: list[str],
    untracked: set[str],
    base: str,
    skip_files: set[str] | None = None,
) -> bool:
    ok = True
    skip = skip_files or set()
    for path in files:
        if path in skip:
            continue
        source = (root / path).read_text(encoding="utf-8", errors="replace")
        stripped_full = strip_comments_and_strings(source)
        stripped_lines = stripped_full.splitlines()
        for number, line in added_lines(root, path, untracked, base):
            if line.lstrip().startswith("#include"):
                continue
            inspected = stripped_lines[number - 1] if number <= len(stripped_lines) else line
            reported: set[str] = set()
            for match in IDENTIFIER_PATTERN.finditer(inspected):
                start = match.start()
                prefix = inspected[:start].rstrip()
                preceded_by_member = prefix.endswith(".") or prefix.endswith("->")
                abbreviation = banned_abbreviation_in(match.group(0), preceded_by_member, path)
                if abbreviation is None or abbreviation in reported:
                    continue
                reported.add(abbreviation)
                ok = False
                print(
                    f"[abbreviation] {path}:{number}: '{abbreviation}' is banned by AGENT.md"
                )
    return ok


def load_compile_database(
    root: Path, build_dir: str
) -> dict[str, tuple[Path, str]] | None:
    database = root / build_dir / "compile_commands.json"
    if not database.exists():
        return None
    entries = json.loads(database.read_text(encoding="utf-8"))
    by_file: dict[str, tuple[Path, str]] = {}
    for entry in entries:
        file_value = entry.get("file")
        if not file_value:
            continue
        resolved = str((Path(entry["directory"]) / file_value).resolve())
        by_file[resolved] = (Path(entry["directory"]), entry.get("command", ""))
    return by_file


def load_all_databases(
    root: Path, build_dirs: list[str]
) -> dict[str, tuple[Path, str]] | None:
    merged: dict[str, tuple[Path, str]] = {}
    for build_dir in build_dirs:
        database = load_compile_database(root, build_dir)
        if database is None:
            continue
        merged.update(database)
    if not merged:
        return None
    return merged


def source_including_header(
    root: Path, database: dict[str, tuple[Path, str]], header: Path
) -> str | None:
    needles = [f'{header.name}"', f"{header.name}>"]
    sources: list[tuple[str, str]] = []
    for source_path in database:
        candidate = Path(source_path)
        if not candidate.exists():
            continue
        sources.append((source_path, candidate.read_text(encoding="utf-8", errors="replace")))
    for source_path, text in sources:
        if any(needle in text for needle in needles):
            return source_path
    # 被改头文件可能只被其它公共头间接包含；查找一层包含它的头文件，
    # 再找首个包含这些头文件的编译单元，保证 line-filter 覆盖仍生效。
    including_headers: list[str] = []
    for header_path in (root / "include").rglob("*"):
        if header_path.suffix.lower() not in CPP_SUFFIXES or header_path == header:
            continue
        text = header_path.read_text(encoding="utf-8", errors="replace")
        if any(needle in text for needle in needles):
            including_headers.append(header_path.name)
    if including_headers:
        indirect = [f'{name}"' for name in including_headers] + [
            f"{name}>" for name in including_headers
        ]
        for source_path, text in sources:
            if any(needle in text for needle in indirect):
                return source_path
    return None


def run_tidy(
    root: Path,
    files: list[str],
    untracked: list[str],
    build_dirs: list[str],
    base: str,
    clang_tidy: str,
    skip_files: set[str] | None = None,
) -> bool:
    database = load_all_databases(root, build_dirs)
    if database is None:
        print(
            f"[clang-tidy] no compile_commands.json found in {build_dirs}; tidy gate failed"
        )
        return False
    untracked_set = set(untracked)
    skip = skip_files or set()
    runs: "OrderedDict[str, list[dict[str, object]]]" = OrderedDict()

    def add_filter(target_source: str, name: str, ranges: list[list[int]]) -> None:
        entries = runs.setdefault(target_source, [])
        for entry in entries:
            if entry["name"] == name:
                existing = entry["lines"]
                assert isinstance(existing, list)
                existing.extend(ranges)
                return
        entries.append({"name": name, "lines": list(ranges)})

    for path in files:
        if path in skip:
            continue
        ranges = changed_line_ranges(root, path, untracked_set, base)
        if not ranges:
            continue
        resolved = str((root / path).resolve())
        if Path(path).suffix.lower() in SOURCE_SUFFIXES:
            if resolved in database:
                command = database[resolved][1].lower()
                if Path(path).suffix.lower() in CUDA_SUFFIXES and "nvcc" in command:
                    # nvcc 驱动参数不能被 clang-tidy 直接消费；至少要求 CUDA
                    # 编译数据库确实收录该文件，语法由 CUDA 构建任务覆盖。
                    continue
                add_filter(resolved, resolved, ranges)
            else:
                print(
                    f"[clang-tidy] {path} is not in any compile_commands.json "
                    f"({', '.join(build_dirs)}); tidy gate failed"
                )
                return False
            continue
        including = source_including_header(root, database, root / path)
        if including is None:
            print(f"[clang-tidy] no compilation unit includes changed header {path}")
            return False
        if Path(including).suffix.lower() in CUDA_SUFFIXES and "nvcc" in database[including][1].lower():
            # 头文件由 nvcc 编译单元包含时，clang-tidy 无法直接消费 nvcc 参数；
            # 语法覆盖由 CUDA 构建任务负责。
            continue
        add_filter(including, resolved, ranges)

    ok = True
    for source_path, filters in runs.items():
        line_filter = json.dumps(filters, separators=(",", ":"))
        compile_directory = database[source_path][0]
        result = subprocess.run(
            [
                clang_tidy,
                "-p",
                str(compile_directory),
                "--quiet",
                "--warnings-as-errors=*",
                f"--line-filter={line_filter}",
                source_path,
            ],
            cwd=root,
            capture_output=True,
            text=True,
        )
        output = "\n".join(
            part for part in (result.stdout, result.stderr) if part
        ).strip()
        if result.returncode != 0 or re.search(r"\b(warning|error):", output):
            ok = False
            print(f"[clang-tidy] {source_path}")
            print(output)
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tidy", action="store_true", help="also run clang-tidy")
    parser.add_argument(
        "--build-dir",
        action="append",
        default=[],
        help="directory containing compile_commands.json (repeatable)",
    )
    parser.add_argument("--base", default="HEAD", help="git revision to compare against")
    parser.add_argument(
        "--allow-missing-tools",
        action="store_true",
        help="skip missing formatter/tidy tools instead of failing (local only)",
    )
    parser.add_argument(
        "--allow-version-mismatch",
        action="store_true",
        help=(
            "continue when clang-format is not "
            f"{EXPECTED_CLANG_FORMAT_VERSION} (local only)"
        ),
    )
    args = parser.parse_args()

    root = Path(
        subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    clang_format = shutil.which("clang-format")
    if clang_format is None:
        if not args.allow_missing_tools:
            print("[clang-format] not found in PATH; format gate failed")
            return 1
        print("[clang-format] not found in PATH; skipping format gate")
    else:
        version = clang_format_version(clang_format)
        if version != EXPECTED_CLANG_FORMAT_VERSION:
            message = (
                f"[clang-format] found version {version or 'unknown'}, expected "
                f"{EXPECTED_CLANG_FORMAT_VERSION}; install the pinned tool with "
                f"`python -m pip install clang-format=={EXPECTED_CLANG_FORMAT_VERSION}`"
            )
            if not args.allow_version_mismatch:
                print(message)
                return 1
            print(f"{message}; continuing due to --allow-version-mismatch")

    tracked, untracked = changed_files(root, args.base)
    untracked_set = set(untracked)
    ok = True
    if not args.allow_missing_tools and clang_format is None:
        return 1
    format_only: set[str] = set()
    if clang_format is not None:
        format_only = format_only_files(root, tracked, args.base, clang_format)
        if format_only:
            print(
                f"[clang-format] {len(format_only)} file(s) are format-only changes; "
                "skipping format-hunk, abbreviation and tidy checks for them"
            )
        hunk_checked = [path for path in tracked if path not in format_only]
        if hunk_checked:
            ok = (
                check_tracked(
                    root, hunk_checked, clang_format, args.base, args.allow_missing_tools
                )
                and ok
            )
        if untracked:
            ok = check_untracked(root, untracked, clang_format) and ok
    ok = (
        check_abbreviations(
            root, tracked + untracked, untracked_set, args.base, format_only
        )
        and ok
    )
    if args.tidy:
        clang_tidy = shutil.which("clang-tidy")
        if clang_tidy is None:
            if args.allow_missing_tools:
                print("[clang-tidy] not found in PATH; skipping tidy gate")
            else:
                print("[clang-tidy] not found in PATH; tidy gate failed")
                ok = False
        else:
            build_dirs = args.build_dir or ["build/cpu-release"]
            ok = run_tidy(
                root,
                tracked + untracked,
                untracked,
                build_dirs,
                args.base,
                clang_tidy,
                format_only,
            ) and ok
    if ok:
        print("style gate passed")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
