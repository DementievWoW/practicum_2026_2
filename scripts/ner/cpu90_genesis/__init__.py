"""CPU-only research adapters for 46a. No dependency from the release image."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Candidate:
    start: int
    end: int
    kind: str
    base: bool = False           # exact 46a output, not ground truth
    anchor: str = ''             # nearby prefix, never the candidate itself
    context: float = 0.          # evidence for the proposed role, [0,1]
    shape: float = 0.            # compatibility with the expected format, [0,1]
    negative: float = 0.         # evidence for a non-PII role, [0,1]

    @property
    def key(self):
        return self.start, self.end, self.kind

    @property
    def local(self):
        # A fixed, uncalibrated utility shared by the search baselines.
        return 1.4 * self.base + 2.0 * self.context + .7 * self.shape - 2.4 * self.negative - 1.25


@dataclass(frozen=True, slots=True)
class Sample:
    """Training-only data. Inference adapters receive (text, pool), never Sample."""
    text: str
    pool: tuple[Candidate, ...]
    gold: frozenset[tuple[int, int, str]]
    group: str


def overlaps(left, right):
    return left.start < right.end and right.start < left.end


def greedy(pool, scores=None):
    """Return a sorted, disjoint tuple of Candidate objects with positive utility."""
    if scores is None:
        scores = [c.local for c in pool]
    pairs = sorted(zip(scores, pool, strict=True), key=lambda p: (-p[0], not p[1].base, p[1].key))
    keep = []
    for score, c in pairs:
        if score > 0 and not any(overlaps(c, chosen) for chosen in keep):
            keep.append(c)
    return tuple(sorted(keep, key=lambda x: x.key))
