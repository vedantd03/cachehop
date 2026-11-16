"""Repository hygiene: nothing secret-shaped in any tracked text file or fixture."""

from __future__ import annotations

import gzip
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
SKIP_DIRS = {".git", ".venv", "build", "dist", ".mypy_cache", ".ruff_cache", ".pytest_cache", "htmlcov"}
SECRET = re.compile(
    r"sk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}"  # Anthropic and OpenAI keys
    r"|AIza[0-9A-Za-z_-]{35}"  # Google API keys
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|(?:api[_-]?key|authorization|x-api-key)[\"']?\s*[:=]\s*[\"'][^\"'\s<>{}]{12,}",
    re.IGNORECASE,
)


def _files() -> list[Path]:
    """The tracked files in a git checkout; every file under the root elsewhere, such as an unpacked sdist."""
    try:
        listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return [
            p
            for p in ROOT.rglob("*")
            if p.is_file() and not SKIP_DIRS & set(p.relative_to(ROOT).parts) and not p.name.endswith((".db", ".pyc"))
        ]
    return [ROOT / name for name in listed.decode().split("\0") if name and (ROOT / name).is_file()]


@pytest.mark.parametrize("path", _files(), ids=lambda p: str(p.relative_to(ROOT)))
def test_no_secrets(path: Path) -> None:
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    match = SECRET.search(data.decode("utf-8", "ignore"))
    assert match is None, f"secret-shaped text in {path.relative_to(ROOT)}: {match.group(0)[:12]}..."
