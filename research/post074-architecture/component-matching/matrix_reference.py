"""Independent coordinator enumeration of exact assignment and required edges."""
import importlib.util
from itertools import combinations, permutations, product
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent


def oracle(weights, columns):
    options = [(0, set())]
    for count in range(1, min(len(weights), columns) + 1):
        for rows in combinations(range(len(weights)), count):
            for cols in permutations(range(columns), count):
                edges = set(zip(rows, cols))
                if all(weights[i][j] > 0 for i, j in edges):
                    options.append((sum(weights[i][j] for i, j in edges), edges))
    best = max(value for value, _ in options)
    paths = [edges for value, edges in options if value == best]
    return best, tuple(sorted(set.intersection(*paths)))


def valid_matching(weights, edges, value):
    assert len({i for i, _ in edges}) == len(edges)
    assert len({j for _, j in edges}) == len(edges)
    assert all(weights[i][j] > 0 for i, j in edges)
    assert sum(weights[i][j] for i, j in edges) == value


def main():
    directory = sys.argv[1] if len(sys.argv) > 1 else "luna"
    path = HERE / directory / "solver.py"
    specification = importlib.util.spec_from_file_location("assignment_candidate", path)
    solver = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(solver)
    counts = {"binary": 0, "ternary": 0}
    groups = [(n, m, 2) for n, m in product(range(4), repeat=2)] + [(2, 3, 3)]
    for n, m, base in groups:
        for flat in product(range(base), repeat=n*m):
            weights = [list(flat[i*m:(i+1)*m]) for i in range(n)]
            expected = oracle(weights, m)
            value, edges, _ = solver.optimum(weights, m)
            assert value == expected[0]
            valid_matching(weights, edges, value)
            assert solver.mandatory(weights, m)[:2] == expected
            assert solver.decomposed(weights, m)[:2] == expected
            counts["binary" if base == 2 else "ternary"] += 1
    chains = []
    for n in (5, 7, 10, 12):
        for missing in (False, True):
            m = n - int(missing)
            weights = [[30 if i in (j, j+1) else 0 for j in range(m)] for i in range(n)]
            expected = (30*m, () if missing else tuple((i, i) for i in range(n)))
            value, edges, _ = solver.optimum(weights, m)
            assert value == expected[0]
            valid_matching(weights, edges, value)
            assert solver.mandatory(weights, m)[:2] == expected
            assert solver.decomposed(weights, m)[:2] == expected
            chains.append({"labels": n, "values": m, "weight": value, "required": len(expected[1])})
    return {"enumerations": counts, "total": sum(counts.values()), "chains": chains}


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True, indent=2))
