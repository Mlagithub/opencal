"""Reject raw configuration path reads and legacy fallback helpers.

Scans src/ and include/OpenCAL/ for configuration lookups that bypass the
generated keys in OpenCAL/config/lbm_keys.hpp.  Run from anywhere:

    py -3 tools/check_config_paths.py
"""
from pathlib import Path
import argparse
import re
import sys

SCANNED_SUFFIXES = {".hpp", ".cpp", ".h", ".cu", ".cuh", ".inl"}
SECTION_ROOTS = ("Physics", "Domain", "Execution", "Zones", "Materials", "InitialCondition")
RAW_PATH_CALL = re.compile(r'(?:\.|->)(?:lookup|subobj|has|view)\s*\(\s*"([^"]*)"')
LEGACY_HELPER = re.compile(r"\b(?:get_val_or|get_opt|get_vec_or)\b")


def is_config_literal(literal: str) -> bool:
    if not literal:
        return False
    token = re.split(r"[./]", literal, maxsplit=1)[0]
    return token in SECTION_ROOTS


def scan_file(path: Path, root: Path, errors: list[str]) -> None:
    rel = path.relative_to(root).as_posix()
    text = path.read_text(encoding="utf-8", errors="replace")
    for match in LEGACY_HELPER.finditer(text):
        line = text.count("\n", 0, match.start()) + 1
        errors.append(
            f"{rel}:{line}: legacy config helper '{match.group(0)}' must be replaced "
            "by generated keys"
        )
    for match in RAW_PATH_CALL.finditer(text):
        literal = match.group(1)
        if is_config_literal(literal):
            line = text.count("\n", 0, match.start()) + 1
            errors.append(
                f"{rel}:{line}: raw configuration path literal \"{literal}\" must be "
                "replaced by a generated key"
            )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    args = parser.parse_args()
    root = Path(args.root).resolve()

    errors: list[str] = []
    key_header_users = 0
    for base_name in ("src", "include/OpenCAL"):
        base = root / base_name
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.suffix not in SCANNED_SUFFIXES:
                continue
            scan_file(path, root, errors)
            text = path.read_text(encoding="utf-8", errors="replace")
            if "OpenCAL/config/lbm_keys.hpp" in text:
                key_header_users += 1

    if key_header_users == 0:
        errors.append("OpenCAL/config/lbm_keys.hpp is not included by any source or header")

    if errors:
        for error in errors:
            print(error)
        return 1
    print(f"config path gate passed ({key_header_users} files use generated keys)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
