"""Heading accents, explicit colour labels and short inline equations."""

import re

ROLES = ("body", "definition", "example", "important")
PALETTE = ("#FFFFFF", "#FFC740", "#58C4FF", "#FF5C5C")
EXPLICIT = {"текст": 0, "определение": 1, "формула": 1, "пример": 2, "важно": 3}
# Offset-preserving math spans. Stop before prose on either side of an inline equation.
# Allow short implicit products (ma, 2x, πr²), but do not consume Russian words.
NUMBER = r"\d+(?:[.,]\d+)?"
VARIABLE = r"(?:[A-Za-zα-ωΔ]{1,3}|[А-Яа-яёЁ])(?:_\d+|\d+|[₀-₉ₓₜ]+)?"
ATOM = rf"(?:{NUMBER}(?:{VARIABLE})?|{VARIABLE}|∞)"
TERM = rf"[-(√]*{ATOM}[²³)]*"
EXPR = rf"{TERM}(?:\s*[+*/×·÷^−-]\s*{TERM})*"
EQUATION = re.compile(rf"(?<!\w){EXPR}(?:\s*(?:=|≤|≥|≈|≠|<|>)\s*{EXPR})+(?!\w)")
