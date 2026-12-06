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
TABLES = {"haru": CARD_FIELDS, "external": ("system",)}


@dataclass(frozen=True)
class Prompts:
    haru: str  # Haru's system prompt: the card in Haru's template
    external: str  # the external model's system prompt


def load(path: Path) -> Prompts:
    """Read and check the prompts; raises ValueError saying what to fix."""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:  # ValueError: bad TOML or not UTF-8
        raise ValueError(f"{path}: {error}") from error
    if unknown := set(data) - set(TABLES):
        raise ValueError(f"{path}: unknown table(s) {sorted(unknown)}; use [haru] and [external]")
    for table, fields in TABLES.items():
        values = data.get(table, {})
        if not isinstance(values, dict):
            raise ValueError(f"{path}: {table} must be a table: write [{table}] on its own line, its fields below it")  # noqa: TRY004
        if unknown := set(values) - set(fields):
            raise ValueError(f"{path}: unknown [{table}] field(s) {sorted(unknown)}; fields are {', '.join(fields)}")
        for key, value in values.items():
            if not isinstance(value, str):
                raise ValueError(f"{path}: [{table}] {key} must be text")  # noqa: TRY004 -- one kind of error for the user
    template = card_templates()["templates"]["ja"]
    card = {key: value.strip() for key, value in data.get("haru", {}).items() if value.strip()}  # "" leaves it out
    for key in ("gender", "backchannel"):  # values Haru's template knows; others it would silently drop
        if key in card and card[key] not in template[key]:
            raise ValueError(f"{path}: [haru] {key} must be one of {', '.join(template[key])} (or delete the line)")
    if not card:
        raise ValueError(f"{path}: [haru] is empty; Haru needs its card (at least persona or name)")
    system = data.get("external", {}).get("system", "").strip()
    if not system:
        raise ValueError(f"{path}: [external] system (the external model's prompt) is missing")
    return Prompts(haru=render_card(card, template), external=system)
