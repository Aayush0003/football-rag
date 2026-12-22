"""Where each document comes from and how it must be credited (stored on every chunk)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    license: str


IFAB_LAWS_2026_27 = Source(
    name="IFAB Laws of the Game 2026/27",
    url="https://www.theifab.com/laws-of-the-game-documents/",
    license="© The IFAB 2026. All rights reserved. Quoted with attribution.",
)
