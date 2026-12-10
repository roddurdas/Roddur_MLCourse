"""Reproducibility and provenance utilities."""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
from pathlib import Path
from typing import Any

import numpy as np


def seed_everything(seed: int, deterministic_torch: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch when it is installed.

    Args:
        seed: Non-negative pseudo-random seed.
        deterministic_torch: Request deterministic PyTorch algorithms. This can
            reduce performance and is therefore configurable.

    Raises:
        ValueError: If ``seed`` is negative.
    """

    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}.")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.use_deterministic_algorithms(True, warn_only=True)


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Calculate a file's SHA-256 digest without loading it all into memory.

    Args:
        path: File to hash.
        chunk_size: Read size in bytes.

    Returns:
        Lower-case hexadecimal SHA-256 digest.
    """

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def git_hash(repo: str | Path) -> str:
    """Return the current git commit, or ``uncommitted`` before the first commit.

    Args:
        repo: Repository working directory.

    Returns:
        Commit hash or a stable fallback string.
    """

    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(repo),
        capture_output=True,
        check=False,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else "uncommitted"


def write_json_atomic(payload: dict[str, Any], path: str | Path) -> None:
    """Write JSON through a sibling temporary file and atomically replace output.

    Args:
        payload: JSON-serializable mapping.
        path: Destination path.
    """

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(destination)
