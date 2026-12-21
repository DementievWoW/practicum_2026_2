"""Disambiguate a vertical 2-column form and a table with a header row."""

import re

from .field_context import refine
from .literals import combine, normalize, supplement, valid
from .structure import aliases, csv_cells


def vertical(text):
    if "\t" not in text:
        return None
    rows = []
    for line in re.finditer(r"[^\r\n]+", text):
        cells = csv_cells(line[0], "\t")
        if len(cells) != 2:
            if rows:
                return None
            continue
        ((i, j), (a, b)) = cells
        key = aliases.get(normalize(line[0][i:j]))
        if aliases.get(normalize(line[0][a:b])):
            return None
        rows.append((key, line.start() + a, line.start() + b))
    keys = {k for k, _, _ in rows if k}
    if len(keys) < 2 or len(keys) * 2 < len(rows):
        return None
    return {(a, b, k) for k, a, b in rows if k and valid(k, text[a:b])}


def decide(text, base):
    fields = vertical(text)
    if fields is None:
        fields = supplement(text)
    return refine(text, combine(base, fields))
