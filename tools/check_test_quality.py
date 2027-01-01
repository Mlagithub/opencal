#!/usr/bin/env python3
"""测试质量门禁：静态检查 tests/ 目录的组织与反模式。

只做能在源码层确定的规则，避免依赖构建配置；每条命中给出 文件:行号。
门禁项：
  1. 测试源只能位于 unit/integration/gpu/mpi 目录，文件统一 test_*.cpp；
  2. 禁止 #undef ASSERT_*（PCH 已固定项目头在前、gtest 在后）；
  3. 禁止测试内定义 *TestAccess/friend 直通私有成员（共享接缝集中在 support/）；
  4. 禁止 #include 已迁移的转发头；
  5. 禁止固定名字的临时路径（必须经 support/temp_dir.hpp）；
  6. 禁止只有 static_assert 或只有 GTEST_SKIP 的伪测试；
  7. 禁止 tests/CMakeLists.txt 再引入 SKIP_PRECOMPILE_HEADERS；
  8. benchmarks 只放 benchmarks/ 且不得进入 gtest_discover_tests。
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS = ROOT / "tests"
ALLOWED_DIRS = {"unit", "integration", "gpu", "mpi", "benchmarks"}
LEGACY_INCLUDES = re.compile(
    r"#include\s*<OpenCAL/(?:"
    r"pipeline/(?:simulation_assembly|driver|state_factory|distribution_spec|time_step_manager)"
    r"|backend/(?:cpu_omp|cpu_serial|executor)"
    r"|physics/model_definition)\.hpp>"
)
TEST_BLOCK = re.compile(r"\bTEST(?:_F|_P)?\s*\(\s*([A-Za-z0-9_]+)\s*,\s*([A-Za-z0-9_]+)\s*\)\s*\{")
RUNTIME_ASSERT = re.compile(r"\b(?:EXPECT|ASSERT)_[A-Z_]+|\b(?:FAIL|ADD_FAILURE)\s*\(")


def strip_strings_and_comments(text: str) -> str:
    # 粗略剥离，仅用于定位测试块结束位置。
    text = re.sub(r"//[^\n]*", "", text)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r'"(?:\\.|[^"\\])*"', '""', text)
    return text


def test_bodies(text: str) -> list[tuple[str, int, str]]:
    cleaned = strip_strings_and_comments(text)
    bodies = []
    for match in TEST_BLOCK.finditer(cleaned):
        depth = 1
        i = match.end()
        while i < len(cleaned) and depth:
            if cleaned[i] == "{":
                depth += 1
            elif cleaned[i] == "}":
                depth -= 1
            i += 1
        body = cleaned[match.end() : i - 1]
        line = cleaned.count("\n", 0, match.start()) + 1
        bodies.append((f"{match.group(1)}.{match.group(2)}", line, body))
    return bodies


def scan_file(path: Path) -> list[str]:
    errors: list[str] = []
    rel = path.relative_to(ROOT).as_posix()
    text = path.read_text(encoding="utf-8", errors="replace")

    if path.suffix == ".cpp":
        top_dir = path.relative_to(TESTS).parts[0]
        if top_dir != "benchmarks" and not path.name.startswith("test_"):
            errors.append(f"{rel}: 测试文件必须以 test_ 开头")
        for index, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#undef ASSERT_"):
                errors.append(f"{rel}:{index}: 禁止 #undef ASSERT_*（PCH 固定包含顺序）")
            m = LEGACY_INCLUDES.search(line)
            if m:
                errors.append(f"{rel}:{index}: 使用了已迁移的转发头 {m.group(0)}")
            if re.search(r'temp_directory_path\(\)\s*/\s*"', line):
                errors.append(f"{rel}:{index}: 固定临时路径与并行构建冲突，改用 support/temp_dir.hpp")
            if re.search(r"\b(?:class|struct)\s+\w*TestAccess\b", line):
                errors.append(f"{rel}:{index}: 测试内不得定义 TestAccess，共享接缝放 tests/support/")

        for name, line, body in test_bodies(text):
            has_runtime = bool(RUNTIME_ASSERT.search(body))
            only_static = (
                "static_assert" in body
                and not has_runtime
                and not re.search(r"\b(?!static_assert\b|SUCCEED\b)[A-Za-z_][A-Za-z0-9_:]*\s*\(", body)
            )
            if only_static:
                errors.append(f"{rel}:{line}: {name} 只有 static_assert，无运行期断言")
            if "GTEST_SKIP" in body and not has_runtime and re.fullmatch(
                r"\s*(?:if\s*\([^{}]*\)\s*)?GTEST_SKIP\(\)[^;]*;\s*", body
            ):
                errors.append(f"{rel}:{line}: {name} 只有 GTEST_SKIP，无断言")
        return errors

    return errors


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true", help="只打印报告，不因违规返回非零")
    args = parser.parse_args()

    errors: list[str] = []
    cpp_files = sorted(TESTS.rglob("*.cpp"))
    for path in cpp_files:
        rel_parts = path.relative_to(TESTS).parts
        if len(rel_parts) < 2 or rel_parts[0] not in ALLOWED_DIRS:
            errors.append(f"tests/{'/'.join(rel_parts)}: 必须位于 {sorted(ALLOWED_DIRS)} 之一")
        errors.extend(scan_file(path))

    cmake = (TESTS / "CMakeLists.txt").read_text(encoding="utf-8", errors="replace")
    if "SKIP_PRECOMPILE_HEADERS" in cmake:
        errors.append("tests/CMakeLists.txt: 禁止 SKIP_PRECOMPILE_HEADERS（全部测试统一使用 PCH）")
    if re.search(r"gtest_discover_tests\s*\(\s*opencal_benchmarks", cmake):
        errors.append("tests/CMakeLists.txt: benchmarks 不得注册到 ctest")
    # 统计层面提示（不失败）：允许 support/ 中的既有访问接缝数量作为可见债务。
    access_headers = [p.relative_to(ROOT).as_posix() for p in (TESTS / "support").glob("*.hpp")
                      if "TestAccess" in p.read_text(encoding="utf-8", errors="replace")]

    for error in errors:
        print(error)
    print(f"[test-quality] scanned {len(cpp_files)} cpp files, "
          f"{len(errors)} violation(s), {len(access_headers)} access seam header(s)")
    if errors and not args.report:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
