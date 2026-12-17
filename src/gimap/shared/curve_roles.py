"""Column roles shared by text-curve readers. Only explicit names decide, never the values."""

from __future__ import annotations

import re


def column_kind(name: str) -> str:
    text = re.sub(r"\([^)]*\)|\[[^]]*\]", "", name).strip().lower()
    if re.fullmatch(r"(?:dq|sigma[_ ]?q|σ[_ ]?q)(?:[_ ]?(?:nm|a|å|m).*)?", text):
        return "dq"
    if re.fullmatch(r"\|?q\|?(?:[xyz]|xy|zxy|_?par|_?perp)?(?:[_ ]?(?:nm|a|å).*)?", text):
        return "q"
    if re.fullmatch(r"(?:(?:i|intensity)[ _-])?(?:sigma|σ|sig|err(?:or)?|di|d_i|sd|std(?:dev)?|uncertainty)"
                    r"(?:[ _-]?\d+|[ _-].+)?", text):
        return "sigma"
    if re.fullmatch(r"(?:i|intensity)(?:[ _-]?\d+|[ _-].+)?", text):
        return "intensity"
    if text in {"pixels", "pixel_count", "npixels"}:
        return "pixels"
    return "unknown"


def named_roles(text: str) -> tuple[str, ...]:
    """A complete q/intensity declaration, or a q column followed by a recognized uncertainty."""
    text = text.strip().lstrip("#%;/").strip()
    if text.lower().startswith("columns:"):
        text = text.partition(":")[2].strip()
    if not text or text[0] in "0123456789.+-":
        return ()
    # Remove units before splitting so “q (1/A)” stays a single field.
    text = re.sub(r"\([^)]*\)|\[[^]]*\]", "", text)
    cells = re.split(r"[,;\t]", text) if re.search(r"[,;\t]", text) else text.split()
    roles = tuple(column_kind(cell) for cell in cells)
    if not roles or roles[0] == "unknown" or "q" not in roles or not ({"intensity", "sigma", "dq"} & set(roles)):
        return ()
    return roles


def checked_roles(lines) -> tuple[str, ...]:
    """Fail before combining data blocks that assign a column to different physical quantities."""
    initial = pending = ()
    started = False
    for line in lines:
        text = line.strip().lstrip("\ufeff")
        if not text:
            continue
        if text[0] not in "0123456789.+-":
            roles = named_roles(text)
            if roles:
                pending = roles
            continue
        if not pending and started:
            continue
        try:
            float(re.split(r"[,;\s]", text, 1)[0])
        except ValueError:
            continue
        if not started:
            initial = pending
            started = True
        elif pending and pending != initial:
            # Standard q I [sigma] may be restated after a legacy block. Do not mix reassigned roles.
            if initial or pending[:2] != ("q", "intensity"):
                raise ValueError("The order of the curve columns changes within the file. Split the data blocks.")
        pending = ()
    return initial
