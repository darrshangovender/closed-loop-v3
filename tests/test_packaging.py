"""Packaging checks: version, direct-URL dependencies, CI steps, .gitignore, machine paths."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest

import closed_loop_v3

REPO = Path(__file__).resolve().parents[1]
PYPROJECT = REPO / "pyproject.toml"
WORKFLOW = REPO / ".github" / "workflows" / "tests.yml"

V1_REFERENCE = re.compile(
    r"closed-loop @ git\+https://github\.com/[A-Za-z0-9_.-]+/closed-loop@v\d+\.\d+\.\d+"
)
V2_REFERENCE = re.compile(
    r"closed-loop-v2 @ git\+https://github\.com/[A-Za-z0-9_.-]+/closed-loop-v2@v\d+\.\d+\.\d+"
)


def _project() -> dict[str, Any]:
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- version


def test_the_package_version_matches_pyproject() -> None:
    assert closed_loop_v3.__version__ == _project()["project"]["version"] == "0.3.0"


def test_the_changelog_and_citation_agree_with_the_version() -> None:
    """Before the release neither file carries a date; at the release both carry the same one."""
    changelog = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
    heading = re.search(r"^## \[0\.3\.0\] - (\S+)$", changelog, re.MULTILINE)
    assert heading is not None, "CHANGELOG.md has no heading for 0.3.0"
    citation = (REPO / "CITATION.cff").read_text(encoding="utf-8")
    assert "version: 0.3.0" in citation
    if heading.group(1) == "Unreleased":
        assert "date-released" not in citation  # set at release, not before
    else:
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", heading.group(1)), heading.group(1)
        released = re.search(r'^date-released: "?(\d{4}-\d{2}-\d{2})"?$', citation, re.MULTILINE)
        assert released is not None, "CHANGELOG.md has a release date and CITATION.cff has none"
        assert released.group(1) == heading.group(1)


# --------------------------------------------------------------------------- dependencies


def _all_requirements() -> list[str]:
    project = _project()["project"]
    found = list(project.get("dependencies", []))
    for group in project.get("optional-dependencies", {}).values():
        found.extend(group)
    return found


def test_the_closed_loop_packages_are_referenced_by_direct_url_and_tag_only() -> None:
    reqs = [r.strip() for r in _all_requirements()]
    v1 = [r for r in reqs if re.match(r"closed[-_.]loop(?![-_.A-Za-z0-9])", r, re.IGNORECASE)]
    v2 = [r for r in reqs if re.match(r"closed[-_.]loop[-_.]v2", r, re.IGNORECASE)]
    assert len(v1) == 1 and V1_REFERENCE.fullmatch(v1[0]), v1
    assert len(v2) == 1 and V2_REFERENCE.fullmatch(v2[0]), v2
    assert v2[0].endswith("@v0.2.0")  # the anchors are v0.2.0's numbers


def test_no_dependency_beyond_the_registered_ones() -> None:
    """The brief adds no dependency: numpy, scipy, scikit-learn, threadpoolctl, the two packages."""
    names = {
        re.split(r"[ <>=@;\[]", r.strip(), maxsplit=1)[0].lower()
        for r in _project()["project"]["dependencies"]
    }
    assert names == {
        "numpy",
        "scipy",
        "scikit-learn",
        "threadpoolctl",
        "closed-loop",
        "closed-loop-v2",
    }
    dev = {
        re.split(r"[ <>=@;\[]", r.strip(), maxsplit=1)[0].lower()
        for r in _project()["project"]["optional-dependencies"]["dev"]
    }
    assert dev == {"pytest", "ruff", "hypothesis", "mypy"}


def test_pyproject_allows_the_direct_reference_and_registers_the_markers() -> None:
    project = _project()
    assert project["tool"]["hatch"]["metadata"]["allow-direct-references"] is True
    markers = " ".join(project["tool"]["pytest"]["ini_options"]["markers"])
    assert "data:" in markers and "slow:" in markers
    assert project["tool"]["mypy"]["files"] == ["closed_loop_v3", "benchmarks", "scripts"]


def test_the_ci_workflow_installs_through_pyproject_and_never_by_bare_name() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert 'pip install -e ".[dev]"' in text  # the direct URLs come from pyproject.toml
    for line in text.splitlines():
        if "pip install" in line:
            assert not re.search(r"closed-loop(?!\s*@)", line), line


def test_the_ci_workflow_runs_the_documented_steps_in_order() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "ubuntu-latest" in text
    assert re.search(r'python-version:.*"3\.11".*"3\.12"', text)
    steps = [
        'pip install -e ".[dev]"',
        "ruff check .",
        "ruff format --check .",
        "mypy",
        "pytest tests/ -q",
        "python benchmarks/run.py --check",
    ]
    positions = [text.index(s) for s in steps]
    assert positions == sorted(positions), "the check steps are out of order"
    assert text.rstrip().endswith("python benchmarks/run.py --check")  # --check runs last
    assert re.search(r"permissions:\s*\n\s+contents: read", text)
    assert "pull_request_target" not in text


# --------------------------------------------------------------------------- .gitignore


def test_gitignore_hides_the_data_but_not_the_manifest_by_its_lines() -> None:
    lines = (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "data/*" in lines and "!data/MANIFEST.json" in lines
    assert lines.index("data/*") < lines.index("!data/MANIFEST.json")  # the later line wins
    assert "benchmarks/.cache/" in lines
    assert not any(line.strip().startswith("benchmarks/reachability") for line in lines)


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_gitignore_hides_the_data_but_not_the_manifest_according_to_git(tmp_path: Path) -> None:
    """Ask git itself, in a scratch repository made under ``tmp_path``."""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / ".gitignore").write_bytes((REPO / ".gitignore").read_bytes())
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args], cwd=scratch, env=env, capture_output=True, text=True, check=False
        )

    assert run("init", "-q").returncode == 0
    for name in ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt", "readme.txt"):
        assert run("check-ignore", "-q", f"data/cmapss/{name}").returncode == 0, name
    assert run("check-ignore", "-q", "data/MANIFEST.json").returncode == 1  # not ignored
    assert run("check-ignore", "-q", "benchmarks/.cache/quick.json").returncode == 0
    for tracked in (
        "benchmarks/results.json",
        "benchmarks/anchors.json",
        "benchmarks/ledger.jsonl",
    ):
        assert run("check-ignore", "-q", tracked).returncode == 1, tracked


# --------------------------------------------------------------------------- the files


def test_the_repository_has_the_files_the_brief_lists() -> None:
    for name in (
        "LICENSE",
        "Makefile",
        "CITATION.cff",
        "CHANGELOG.md",
        "README.md",
        "pyproject.toml",
        ".gitignore",
        ".github/workflows/tests.yml",
        "benchmarks/run.py",
        "benchmarks/README.md",
        "benchmarks/anchors.json",
        "scripts/make_anchors.py",
        "scripts/reachability.py",
        "data/MANIFEST.json",
    ):
        assert (REPO / name).is_file(), name
    assert "MIT License" in (REPO / "LICENSE").read_text(encoding="utf-8")


def test_the_readme_skeleton_has_what_the_pipeline_needs() -> None:
    text = (REPO / "README.md").read_text(encoding="utf-8")
    assert text.startswith("# closed-loop v0.3")
    assert "simulated by NASA's C-MAPSS engine model. It is not field data." in text
    assert text.count("<!-- RESULTS:BEGIN -->") == 1 and text.count("<!-- RESULTS:END -->") == 1
    assert text.index("<!-- RESULTS:BEGIN -->") < text.index("<!-- RESULTS:END -->")
    assert "## Reproducing" in text and "## Tests" in text


def test_the_makefile_targets_match_the_ci_steps() -> None:
    text = (REPO / "Makefile").read_text(encoding="utf-8")
    assert (
        "benchmarks/run.py --check" in text and "-m mypy" in text and "ruff format --check" in text
    )


# --------------------------------------------------------------------------- machine paths

# Built from pieces so that this file does not match itself.
WINDOWS_USER_PATH = re.compile("[A-Za-z]:" + r"[\\/]+" + "Users" + r"[\\/]", re.IGNORECASE)
UNIX_HOME_PATH = re.compile(r"(?<![A-Za-z0-9_.-])/(?:" + "Users|home" + r")/[^/\s`'\"]+/")
SHARED_LOCK_FOLDER = re.compile("Dixon" + "-HQ", re.IGNORECASE)
FORBIDDEN = (WINDOWS_USER_PATH, UNIX_HOME_PATH, SHARED_LOCK_FOLDER)

TEXT_SUFFIXES = {".py", ".md", ".json", ".toml", ".yml", ".yaml", ".txt", ".cfg", ".ini", ".lock"}
TEXT_NAMES = {"Makefile", ".gitignore", ".gitattributes", "LICENSE"}
SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
    ".hypothesis",
    "build",
    "dist",
    ".cache",
    "progress",
}


def scan(root: Path) -> dict[str, list[int]]:
    """Files under ``root`` (as posix paths) with the line numbers that match a forbidden pattern.

    Skips what ``.gitignore`` hides: caches, environments, ``data/*`` except the manifest.
    """
    hits: dict[str, list[int]] = {}
    for folder, dirs, files in os.walk(root):
        rel_folder = Path(folder).relative_to(root).as_posix()
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.endswith(".egg-info")]
        if rel_folder == "data":
            dirs[:] = []
        for name in files:
            path = Path(folder) / name
            rel = path.relative_to(root).as_posix()
            if rel_folder == "data" and name != "MANIFEST.json":
                continue
            if path.suffix not in TEXT_SUFFIXES and name not in TEXT_NAMES:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            lines = [
                i
                for i, ln in enumerate(text.splitlines(), 1)
                if any(p.search(ln) for p in FORBIDDEN)
            ]
            if lines:
                hits[rel] = lines
    return hits


def test_the_scanner_finds_a_machine_path_and_skips_ignored_folders(tmp_path: Path) -> None:
    windows = "C" + ":" + "\\" + "Users" + "\\someone\\x"
    unix = "/" + "Users" + "/someone/project/"
    (tmp_path / "a.py").write_text(f'P = "{windows}"\n', encoding="utf-8")
    (tmp_path / "b.md").write_text(f"see {unix} here\n", encoding="utf-8")
    (tmp_path / "c.md").write_text("fine\n/ok/path\n", encoding="utf-8")
    (tmp_path / "d.txt").write_text("the Dixon" + "-HQ folder\n", encoding="utf-8")
    (tmp_path / ".hypothesis").mkdir()
    (tmp_path / ".hypothesis" / "e.txt").write_text(windows, encoding="utf-8")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "train.txt").write_text(windows, encoding="utf-8")
    assert scan(tmp_path) == {"a.py": [1], "b.md": [1], "d.txt": [1]}


def test_no_machine_path_in_any_text_file_of_the_repository() -> None:
    hits = scan(REPO)
    assert hits == {}, "machine path (line numbers) in: " + ", ".join(
        f"{k}:{v}" for k, v in hits.items()
    )
