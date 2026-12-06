"""The prompts, from a TOML file (``config/default.toml``, or ``--config``).

``[haru]`` is Haru's character card, put into Haru's own template; ``[external]``
holds the external model's system prompt in full.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from haru_mlx.prompt import CARD_FIELDS, card_templates, render_card

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "config" / "default.toml"
CHOICES = {"gender": ("female", "male"), "backchannel": ("low", "mid", "high")}


@dataclass(frozen=True)
class Prompts:
    haru: str  # Haru's system prompt: the card in Haru's template
    external: str  # the external model's system prompt


def load(path: Path) -> Prompts:
    """Read and check the prompts; raises ValueError saying what to fix."""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ValueError(f"{path}: {error}") from error
    if unknown := set(data) - {"haru", "external"}:
        raise ValueError(f"{path}: unknown table(s) {sorted(unknown)}; use [haru] and [external]")
    card = data.get("haru", {})
    if unknown := set(card) - set(CARD_FIELDS):
        raise ValueError(f"{path}: unknown [haru] field(s) {sorted(unknown)}; fields are {', '.join(CARD_FIELDS)}")
    for key, value in card.items():
        if not isinstance(value, str):
            raise ValueError(f"{path}: [haru] {key} must be text")  # noqa: TRY004 -- one kind of error for the user
        if key in CHOICES and value not in CHOICES[key]:
            raise ValueError(f"{path}: [haru] {key} must be one of {', '.join(CHOICES[key])}")
    system = data.get("external", {}).get("system", "")
    if unknown := set(data.get("external", {})) - {"system"}:
        raise ValueError(f"{path}: unknown [external] field(s) {sorted(unknown)}; the field is system")
    if not isinstance(system, str) or not system.strip():
        raise ValueError(f"{path}: [external] system (the external model's prompt) is missing")
    return Prompts(haru=render_card(card, card_templates()["templates"]["ja"]), external=system.strip())
