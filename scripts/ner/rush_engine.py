"""Offline, additive Q51 inference with frozen local checkpoints."""

from collections import defaultdict
from functools import cached_property
from itertools import chain
from pathlib import Path

import pii_rules
from scraber import features, wis
from scraber80 import file_hash, inventory

BASE = Path(__file__).resolve().parents[2] / "experiments/ner"
E8_HASH = "5bf9cc3e19778e22ea447872b84b1b046a017c205a69ff8ebe1397c5d1ffa11a"
Span = tuple[int, int, str]


def _overlaps(span: Span, rules: set[Span]) -> bool:
    a, b, _ = span
    return any(a < y and x < b for x, y, _ in rules)


def select(rules: set[Span], extra: dict[Span, float], threshold: float) -> set[Span]:
    """Keep every rule; maximize extra score surplus above the strict threshold."""
    free = {span: p for span, p in extra.items() if not _overlaps(span, rules)}
    return rules | wis(free, threshold)


class Engine:
    """Load CPU predictors lazily and cache them on this instance."""

    @cached_property
    def _labels(self):
        return frozenset(inventory()[0])

    @cached_property
    def _e8(self):
        import torch
        from lex_run import Lex
        from lex_speed import compact

        path = BASE / "lex-pilot/E8.pt"
        if file_hash(path) != E8_HASH:
            raise ValueError(f"Unverified E8 checkpoint: {path}")
        model = Lex(8).eval()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["weights"])
        return compact(model)[0]

    @cached_property
    def _sparse(self):
        from lexv2 import load

        return load("sparse-42")

    @cached_property
    def _b7(self):
        from balance_train import load_checkpoint
        from none_run import TYPES

        model, meta = load_checkpoint(BASE / "ml_scraber/balance/B7/model.pt")
        if (meta["arm"], meta["types"]) != ("B7", TYPES):
            raise ValueError("Unexpected B7 checkpoint metadata")
        return model

    def candidates(self, text: str, route: str) -> tuple[set[Span], dict[Span, float]]:
        """Return fixed rules and scored exact typed proposals on the original text."""
        if route not in ("e8", "sparse"):
            raise ValueError(f"Unknown route: {route!r}; expected 'e8' or 'sparse'")
        raw = pii_rules.scan(text)
        labels = self._labels
        rules = {(c.start, c.end, c.type) for c in pii_rules.select(raw) if c.type in labels}
        if not text.strip():
            return rules, {}

        proposed = self._e8(text)
        if route == "sparse":
            proposed = proposed | self._sparse(text)
        proposed = {(a, b, k) for a, b, k in proposed if k in labels and 0 <= a < b <= len(text)}
        extra = sorted(span for span in proposed if not _overlaps(span, rules))
        if not extra:
            return rules, {}

        import torch
        import v3_fields
        import v3_lexicon
        from none_run import INDEX, matrix

        # Match the typed Foundation votes without repeating scan. Untyped
        # structural proposals contribute no features; context cannot add output spans.
        pool = defaultdict(set)
        for a, b, k in proposed:
            pool[a, b].add(k)
        for c in chain(raw, v3_fields.proposals(text, raw), v3_lexicon.proposals(text, raw)):
            if c.type in labels and 0 <= c.start < c.end <= len(text):
                pool[c.start, c.end].add(c.type)

        intervals = sorted({(a, b) for a, b, _ in extra})
        rows = {ab: i for i, ab in enumerate(intervals)}
        row_ids = [rows[a, b] for a, b, _ in extra]
        type_ids = [INDEX[k] for _, _, k in extra]
        with torch.inference_mode():
            entity, kind, _, _, _ = self._b7(matrix(features(text, ab, pool) for ab in intervals))
            # As in balance_eval, ignore offset and quality heads. Use the
            # proposed class instead of argmax, with the original 70-way softmax.
            scores = entity.sigmoid()[row_ids] * kind.softmax(-1)[row_ids, type_ids]
        return rules, dict(zip(extra, scores.tolist(), strict=True))
