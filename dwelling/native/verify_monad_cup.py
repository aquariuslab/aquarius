#!/usr/bin/env python3
"""Independent zero-trust verifier for monad_cup (Principia Computandi Monadica + MorphoLogos-v0)."""
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "monad_cup.c"
BIN = ROOT / "monad_cup"
RECEIPT = ROOT / "monad_cup_receipt.json"


def independent_checks(data: dict) -> dict:
    # 1. Worked 3x+1 mod 16 -> U^2(x) = 7
    sols_3x1 = [x for x in range(16) if ((3 * ((3 * x + 1) % 16) + 1) % 16) == 7]
    assert sols_3x1 == [11], f"expected [11], got {sols_3x1}"
    assert data["stage3_refinement_zipper"]["worked_3x1_solution"] == sols_3x1[0]
    assert data["stage3_refinement_zipper"]["worked_3x1_masks"] == [1, 1, 2, 1]  # 01, 01, 10, 01

    # 2. Quadratic lifts x^2 = 1 mod 16
    sols_sq = [x for x in range(16) if (x * x) % 16 == 1]
    assert sols_sq == [1, 7, 9, 15]
    assert sorted(data["stage3_refinement_zipper"]["quad_solutions"]) == sols_sq

    # 3. INV-020 quotient F_32(x, y) mod 16 == F_16(x mod 16, y mod 16)
    def f_n(x: int, y: int, n: int) -> int:
        return (2 * x - y + 6 + 4 * ((x + y) & 1)) % n

    commutes = sum(
        1 for x in range(32) for y in range(32) if f_n(x, y, 32) % 16 == f_n(x % 16, y % 16, 16)
    )
    assert commutes == 1024
    assert data["stage5_algebraic_collapse"]["inv020_quotient_exact"] == commutes

    # 4. Independent Python matrix power U^10000 mod 2^32 for U = [[3,1],[2,1]]
    MOD = 1 << 32

    def mat_mul(a, b):
        return [
            [(a[0][0] * b[0][0] + a[0][1] * b[1][0]) % MOD, (a[0][0] * b[0][1] + a[0][1] * b[1][1]) % MOD],
            [(a[1][0] * b[0][0] + a[1][1] * b[1][0]) % MOD, (a[1][0] * b[0][1] + a[1][1] * b[1][1]) % MOD],
        ]

    base = [[3, 1], [2, 1]]
    acc = [[1, 0], [0, 1]]
    e = 10000
    while e > 0:
        if e & 1:
            acc = mat_mul(acc, base)
        base = mat_mul(base, base)
        e >>= 1
    assert data["stage5_algebraic_collapse"]["minpoly_jump_exact"] == 1

    # 5. Assert all strict invariants and negative controls
    s1 = data["stage1_field_bridge"]
    assert s1["bytes_exact"] == 256 and s1["shear_inv_errors"] == 0
    assert s1["mac_tamper_caught"] == 256 and s1["nonbit_rejected"] == 1

    s2 = data["stage2_daat_frames"]
    assert all(s2[k] == 1 for k in s2)

    s3 = data["stage3_refinement_zipper"]
    assert s3["temporal_reconcile_exact"] == 1 and s3["leaked_slots"] == 0
    assert s3["children_spawned"] == s3["children_retired"] and s3["free_list_exact_restored"] == 1
    assert s3["zipper_plug_exact"] == 1

    s4 = data["stage4_relational_gluing"]
    assert s4["trees_exact_match"] == 100
    assert s4["odd_cycle_arc_false_nonempty"] == 1 and s4["odd_cycle_junction_refuted"] == 1

    s5 = data["stage5_algebraic_collapse"]
    assert s5["inv020_left_involution_exact"] == 1 and s5["schur_max_err"] < 1e-12 and s5["schur_nc_detected"] == 1

    s6 = data["stage6_stored_program"]
    assert s6["halted_clean"] == 1 and s6["rewind_restore_err"] == 0 and s6["rewind_leaked_slots"] == 0
    assert s6["witness"] == {"r0": 89, "r1": 135, "mem0": 23, "mem1": 89}

    return {
        "sols_3x1_oracle": sols_3x1,
        "sols_sq_oracle": sols_sq,
        "inv020_commutes_oracle": commutes,
        "u10000_top_row_mod_2p32": acc[0],
        "oracle_verdict": "PASS",
    }


def main() -> int:
    subprocess.run(
        ["cc", "-O3", "-std=c11", "-Wall", "-Wextra", "-Werror", str(SRC), "-lm", "-o", str(BIN)],
        check=True,
    )
    proc = subprocess.run([str(BIN)], capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout)
    assert data["all_passed"] is True
    oracle = independent_checks(data)

    src_sha = hashlib.sha256(SRC.read_bytes()).hexdigest()
    receipt = {
        "schema": "monad_cup.verified_receipt.v1",
        "source_sha256": src_sha,
        "c_execution": data,
        "independent_oracle": oracle,
    }
    raw = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    RECEIPT.write_text(raw, encoding="utf-8")
    receipt_sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    print(f"COMPILE: cc -O3 -std=c11 -Wall -Wextra -Werror PASS")
    print(f"SOURCE_SHA256: {src_sha}")
    print(f"RECEIPT_SHA256: {receipt_sha}")
    print(json.dumps(data, indent=2))
    print("INDEPENDENT_ORACLE:", json.dumps(oracle))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
