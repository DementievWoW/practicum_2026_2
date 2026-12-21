"""Isolated mutations of the four Astra 074 counterexamples."""
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from experiment import run
import checked

expected = {
    "074.01": ("parser_positions", "074.01"),
    "074.11": ("parser_positions", "074.11"),
    "074.26": ("parser_positions", "074.26"),
    "073.11": ("ink_rectangles", "073.11", 8),
    "074.26.mask": ("mask_iou", "074.26", "1"),
}
results = {}
original_route = checked.route
traces = []
def observe(*args, **kwargs):
    result = original_route(*args, **kwargs)
    if len(args) > 3 and args[3] == "073.11":
        traces.append(result[2])
    return result

for mutation, failure in expected.items():
    with tempfile.TemporaryDirectory() as tmp:
        try:
            with patch.object(checked, "route", observe):
                run(Path(tmp), mutation)
        except AssertionError as error:
            assert error.args == (failure,), (mutation, error.args)
            results[mutation] = {"rejected": True, "check": list(failure)}
        else:
            raise AssertionError(f"undetected mutation: {mutation}")
assert traces[-1]["histogram"] == [10000, 324]
results["073.11"]["actual_histogram"] = traces[-1]["histogram"]
print(json.dumps(results, sort_keys=True, indent=2))
