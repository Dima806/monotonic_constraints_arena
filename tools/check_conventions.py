"""House and project convention checks (the mechanical ``make conventions`` gate).

Fails (exit 1) on any finding. Checks, in order:

1. No em dashes or en dashes anywhere (prose, code, notebook sources).
2. uv-only: no pip / poetry / conda / venv install commands in code or config.
3. Notebooks are named only from the allowed 01-06 set (none extra, none renumbered).
4. Monotonicity-checked: a test verifies the constrained fit is monotone on a dense grid,
   so the claim is measured, never read off the config flag.

This file is deliberately dependency-free and prints human-readable findings.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EM_DASH = "\u2014"
EN_DASH = "\u2013"

FORBIDDEN_INSTALL = (
    "pip install",
    "pip3 install",
    "poetry add",
    "poetry install",
    "conda install",
    "python -m venv",
    "virtualenv ",
    "easy_install",
)

IGNORE_DIRS = {
    ".git",
    ".venv",
    "outputs",
    "__pycache__",
    ".ipynb_checkpoints",
    ".ruff_cache",
    ".pytest_cache",
    ".mypy_cache",
    "node_modules",
    ".llm",
    ".agents",
    "agent",
    ".claude",
    "build",
    "dist",
}
IGNORE_FILES = {"uv.lock", "LICENSE"}
SELF = Path(__file__).name

DASH_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".toml", ".cfg", ".ini", ".txt", ".sh"}
DASH_NAMES = {"Makefile"}
INSTALL_SUFFIXES = {".py", ".toml", ".sh"}
INSTALL_NAMES = {"Makefile"}

ALLOWED_NOTEBOOKS = {
    "01_the_relationship_everyone_knows.ipynb",
    "02_the_wiggle_in_the_sparse_region.ipynb",
    "03_the_one_line_fix.ipynb",
    "04_what_it_costs_and_where_it_helps.ipynb",
    "05_regulated_and_extrapolation.ipynb",
    "06_what_to_actually_do.ipynb",
}

MONOTONICITY_TEST = ROOT / "tests" / "test_constrained_monotone.py"


def _iter_files() -> list[Path]:
    files: list[Path] = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in IGNORE_DIRS for part in path.relative_to(ROOT).parts):
            continue
        if path.name in IGNORE_FILES:
            continue
        files.append(path)
    return files


def _notebook_sources(path: Path) -> list[tuple[int, str]]:
    """Return (cell_index, source_text) for every code and markdown cell."""
    try:
        notebook = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return []
    lines: list[tuple[int, str]] = []
    for index, cell in enumerate(notebook.get("cells", [])):
        if cell.get("cell_type") in {"code", "markdown"}:
            lines.append((index, "".join(cell.get("source", []))))
    return lines


def check_dashes(files: list[Path]) -> list[str]:
    findings: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT)
        if path.suffix == ".ipynb":
            for index, source in _notebook_sources(path):
                if EM_DASH in source or EN_DASH in source:
                    findings.append(f"{rel}: em/en dash in cell {index}")
            continue
        if path.suffix not in DASH_SUFFIXES and path.name not in DASH_NAMES:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for number, line in enumerate(text.splitlines(), start=1):
            if EM_DASH in line or EN_DASH in line:
                findings.append(f"{rel}:{number}: em/en dash")
    return findings


def check_uv_only(files: list[Path]) -> list[str]:
    findings: list[str] = []
    for path in files:
        if path.name == SELF:
            continue
        rel = path.relative_to(ROOT)
        texts: list[str] = []
        if path.suffix == ".ipynb":
            texts = [source for _, source in _notebook_sources(path)]
        elif path.suffix in INSTALL_SUFFIXES or path.name in INSTALL_NAMES:
            texts = [path.read_text(encoding="utf-8", errors="ignore")]
        for text in texts:
            for token in FORBIDDEN_INSTALL:
                if token in text:
                    findings.append(f"{rel}: forbidden install command {token!r} (use uv)")
    return findings


def check_notebooks() -> list[str]:
    notebooks_dir = ROOT / "notebooks"
    if not notebooks_dir.is_dir():
        return []
    findings: list[str] = []
    for path in sorted(notebooks_dir.glob("*.ipynb")):
        if ".ipynb_checkpoints" in path.parts:
            continue
        if path.name not in ALLOWED_NOTEBOOKS:
            findings.append(f"notebooks/{path.name}: not in the allowed 01-06 set")
    return findings


def check_monotonicity_checked() -> list[str]:
    if not MONOTONICITY_TEST.is_file():
        return [f"{MONOTONICITY_TEST.relative_to(ROOT)}: missing (monotonicity-checked rule)"]
    text = MONOTONICITY_TEST.read_text(encoding="utf-8")
    needs = ("violation_report", "feature_grid", "assert")
    missing = [token for token in needs if token not in text]
    mentions_grid = "dense" in text.lower() or "grid" in text.lower()
    findings: list[str] = []
    if missing or not mentions_grid:
        findings.append(
            "tests/test_constrained_monotone.py: must verify constrained monotonicity on a "
            "dense grid (expected references to violation_report, feature_grid, a dense grid, "
            "and an assert)"
        )
    return findings


def main() -> int:
    files = _iter_files()
    groups = {
        "no em/en dashes": check_dashes(files),
        "uv-only": check_uv_only(files),
        "notebooks 01-06": check_notebooks(),
        "monotonicity-checked": check_monotonicity_checked(),
    }
    total = 0
    for name, findings in groups.items():
        if findings:
            total += len(findings)
            print(f"[FAIL] {name}: {len(findings)} finding(s)")
            for finding in findings:
                print(f"    - {finding}")
        else:
            print(f"[ok]   {name}")
    if total:
        print(f"\n{total} convention finding(s). Fix them.")
        return 1
    print("\nAll conventions pass.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
