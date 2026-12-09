"""pricklypair | minimal quantum witness sector compiler.

For a finite monotone permission graph A with minimal winning groups W:
construct the incompatibility graph G(W) whose edges connect disjoint groups.
Color it minimally. Each color class is pairwise intersecting, hence avoids
the no-cloning obstruction for sharing one unknown quantum secret. A is
exactly the OR of all those monotone subpolicies, one per independently minted
quantum-state sector.

This is combinatorial compilation. It DOES NOT generate quantum hardware,
a quantum secret-sharing code, or a security proof for an implementation.
"""
from collections import Counter
from dual_access_lattice import all_monotone, minimal_winners, subsets, value
import json


def compile_sectors(winners: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    if not winners:
        return ()
    ordered = sorted(winners, key=lambda s: (bin(s).count('1'), s))
    best: list[list[int]] = [[s] for s in ordered]

    def visit(i: int, sectors: list[list[int]]) -> None:
        nonlocal best
        if len(sectors) >= len(best):
            return
        if i == len(ordered):
            best = [x.copy() for x in sectors]
            return
        w = ordered[i]
        for s in sectors:
            if all(w & prior for prior in s):
                s.append(w)
                visit(i + 1, sectors)
                s.pop()
        sectors.append([w])
        visit(i + 1, sectors)
        sectors.pop()

    if len(ordered) <= 1:
        return (tuple(ordered),)
    visit(0, [])
    return tuple(tuple(s) for s in best)


def evaluate_sectors(sectors: tuple[tuple[int, ...], ...], available: int) -> bool:
    return any(any((available & winning) == winning for winning in sector)
               for sector in sectors)


def transcript(n: int, winners: tuple[int, ...]) -> dict:
    sectors = compile_sectors(winners)
    return {
        "minimal_winning_groups": [[i for i in range(n) if w & (1 << i)]
                                   for w in winners],
        "independent_quantum_state_sectors": len(sectors),
        "sector_groups": [[[i for i in range(n) if w & (1 << i)] for w in group]
                          for group in sectors]
    }


def run() -> dict:
    distribution: dict[str, dict[str, int]] = {}
    checked = 0
    for n in range(1, 5):
        hist = Counter()
        for policy in all_monotone(n):
            winners = minimal_winners(policy, n)
            sectors = compile_sectors(winners)
            assert sectors and all(
                w1 & w2 for g in sectors for w1 in g for w2 in g
            ), ("same-sector disjoint groups", n, policy)
            assert sorted(w for g in sectors for w in g) == sorted(winners)
            for available in subsets(n):
                assert evaluate_sectors(sectors, available) == bool(
                    value(policy, available)
                ), ("non-equivalent compiled policy", n, policy, available)
            hist[len(sectors)] += 1
            checked += 1
        distribution[str(n)] = {str(k): hist[k] for k in sorted(hist)}

    owner, alice, bob = 1, 2, 4
    # Owner AND (Alice OR Bob) has a shared owner, so one quantum sector.
    owner_compiled = transcript(3, (owner | alice, owner | bob))
    assert owner_compiled["independent_quantum_state_sectors"] == 1
    # Alice OR Bob allows disjoint authorization, hence distinct minted states.
    either_compiled = transcript(3, (alice, bob))
    assert either_compiled["independent_quantum_state_sectors"] == 2
    # 2-of-3 is single-quantum-secret admissible; 1-of-3 is not.
    two_of_three = transcript(3, (3, 5, 6))
    assert two_of_three["independent_quantum_state_sectors"] == 1
    one_of_three = transcript(3, (1, 2, 4))
    assert one_of_three["independent_quantum_state_sectors"] == 3
    return {
        "status": "PASS", "monotone_access_structures_compiled": checked,
        "required_quantum_sectors_by_device_count": distribution,
        "owner_and_either_backup": owner_compiled,
        "either_independent_backup": either_compiled,
        "two_of_three": two_of_three,
        "one_of_three": one_of_three,
        "claim": "Each generated sector has intersecting winners and OR(sectors) equals the original policy"
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
