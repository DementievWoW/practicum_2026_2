"""Experimental, CPU-only pass over 11b spans. No annotations are loaded."""

from . import (
    sol_address,
    sol_auth,
    sol_auto,
    sol_bank,
    sol_cards,
    sol_cookie,
    sol_geo,
    sol_passport,
    sol_people,
    sol_work,
)

# Check explicit containing fields before resolving their embedded values.
ORDER = (
    sol_cookie,
    sol_auth,
    sol_auto,
    sol_bank,
    sol_cards,
    sol_passport,
    sol_address,
    sol_geo,
    sol_people,
    sol_work,
)


def validate(text, spans, allowed=None):
    last = 0
    for a, b, k in sorted(spans):
        if not (type(a) is type(b) is int and last <= a < b <= len(text)):
            raise ValueError(f"Bad or overlapping interval: {a}..{b} {k}")
        if allowed is not None and k not in allowed:
            raise ValueError(f"Unknown output class {k}")
        last = b


def resolve(text, original, modules=ORDER, allowed=None):
    current = set(original)
    validate(text, current, allowed)
    trace = {}
    for module in modules:
        paths = {}
        result = module.extend(text, current.copy(), paths)
        if not isinstance(result, set):
            raise TypeError(module.__name__)
        if result != current:
            validate(text, result, allowed)
            for x in current - result:
                trace.pop(x, None)
            for x in result - current:
                if x not in paths:
                    raise ValueError((module.__name__, x, "missing subtype"))
                trace[x] = (module.__name__[4:], paths[x])
        current = result
    # Describe existing complete credentials without changing their official label.
    for a, b, k in sorted(current):
        x = (a, b, k)
        if k == "COOKIE" and x not in trace:
            m = sol_cookie._PAIR.fullmatch(text[a:b])
            if m:
                subtype = sol_cookie._subtype(m["name"], m["value"])
                if subtype:
                    trace[x] = ("cookie", subtype)
        if k == "ТОКЕН" and x not in trace:
            trace[x] = ("auth", "standalone_token")
    return current, trace
