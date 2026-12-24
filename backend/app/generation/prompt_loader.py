"""Prompt files live in app/generation/prompts/ and are versioned like code.

Each loaded prompt carries a short content hash, so every answer records exactly which
prompt text produced it (useful when comparing eval runs).
"""

import hashlib
from dataclasses import dataclass
from functools import cache
from pathlib import Path

PROMPT_DIR = Path(__file__).parent / "prompts"


@dataclass(frozen=True)
class Prompt:
    name: str
    text: str
    version: str  # first 8 hex chars of sha256 of the raw file


@cache
def load_prompt(name: str, **variables: str) -> Prompt:
    raw = (PROMPT_DIR / f"{name}.md").read_text(encoding="utf-8")
    version = hashlib.sha256(raw.encode()).hexdigest()[:8]
    return Prompt(name=name, text=raw.format(**variables).strip(), version=version)
