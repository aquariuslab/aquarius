"""pricklypair | exhaustive mirror-dual access-structure experiment.

Research object: for a finite device set D and a monotone authorization
predicate A, its mirror is B(S)=1-A(D\\S) for a set S of lost devices.
No encryption, quantum simulation, or cryptographic novelty claimed.
"""
from itertools import combinations
import json


def subsets(n: int) -> tuple[int, ...]:
    return tuple(range(1 << n))


def bit_count(mask: int) -> int:
    return mask.bit_count()


def all_monotone(n: int):
    domain = subsets(n)
    for truth in range(1 << (1 << n)):
        if truth & 1:  # authorization by an empty set is disallowed
            continue
        if not (truth >> ((1 << n) - 1)) & 1:
            continue
        valid = True
        for s in domain:
            if not (truth >> s) & 1:
                continue
            for t in domain:
                if (s & t) == s and not (truth >> t) & 1:
                    valid = False
                    break
            if not valid:
                break
        if valid:
            yield truth


def value(table: int, mask: int) -> int:
    return (table >> mask) & 1


def mirror(table: int, n: int) -> int:
    full = (1 << n) - 1
    return sum((1 - value(table, full ^ mask)) << mask for mask in subsets(n))


def minimal_winners(table: int, n: int) -> tuple[int, ...]:
    domain = subsets(n)
    return tuple(s for s in domain if value(table, s) and not any(
        value(table, t) and t != s and (t & s) == t for t in domain
    ))


def minimal_hitting_sets(winners: tuple[int, ...], n: int) -> tuple[int, ...]:
    domain = subsets(n)
    return tuple(s for s in domain if all(s & w for w in winners) and not any(
        t != s and (t & s) == t and all(t & w for w in winners) for t in domain
    ))


def run() -> dict:
    counts = {}
    quantum_compatible = {}
    self_dual = {}
    for n in range(1, 5):
        observed = 0
        compatible_count = 0
        self_dual_count = 0
        for policy in all_monotone(n):
            mirrored = mirror(policy, n)
            assert mirror(mirrored, n) == policy, ("non-involution", n, policy)
            winning = minimal_winners(policy, n)
            blocks = minimal_winners(mirrored, n)
            assert blocks == minimal_hitting_sets(winning, n), (
                "transversal mismatch", n, policy)
            compatible = all(w1 & w2 for w1 in winning for w2 in winning)
            if compatible:
                compatible_count += 1
                # In a valid single-quantum-secret access structure, any
                # authorized set is also an availability cutset.
                for s in subsets(n):
                    if value(policy, s):
                        assert value(mirrored, s), (
                            "authorized set failed to block its complement", n, policy, s)
            if mirrored == policy:
                self_dual_count += 1
                assert compatible, ("self-dual structure violates no-cloning", n)
            assert all(value(policy, s) <= value(policy, t)
                       for s in subsets(n) for t in subsets(n)
                       if s & t == s)
            observed += 1
        counts[str(n)] = observed
        quantum_compatible[str(n)] = compatible_count
        self_dual[str(n)] = self_dual_count
    # owner AND (finance A OR finance B)
    owner, a, b = (1 << i for i in range(3))
    rule = lambda s: bool(s & owner) and bool(s & (a | b))
    table = sum(int(rule(s)) << s for s in subsets(3))
    assert minimal_winners(table, 3) == (owner | a, owner | b)
    assert minimal_hitting_sets(minimal_winners(table, 3), 3) == (owner, a | b)
    return {"status": "PASS", "device_counts_tested": [1, 2, 3, 4],
            "nonconstant_monotone_policies_checked": counts,
            "no_cloning_compatible_access_structures": quantum_compatible,
            "mirror_self_dual_access_structures": self_dual,
            "claim": "M(M(A))=A and blocking sets are minimal hitting sets",
            "example_minimal_winning": ["owner+financeA", "owner+financeB"],
            "example_minimal_blocking": ["owner", "financeA+financeB"]}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
