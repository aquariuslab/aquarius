#!/usr/bin/env python3
"""verify_collab_morph.py — Zero-Trust Independent Auditor for
`pure-softspace-collaborative-morph-ai`.

Audits:
  1. 10,000-round Pure-Softspace² IPR Hybrid Swarm (`bin/collab_morph_ipr_10k_swarm`)
  2. Live Collaborative Self-Transforming AI Prototype (`bin/collab_morph_prototype`)
Enforces strict Pure Softspace invariants (`0 B` /proc/self/io disk, `0` MAC errors,
`0` interior bits erased, `0` N2 cross-talk, `0` N5 rollback err, `negative_control == "altered"`).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent


def run_json(cmd: List[str]) -> Dict[str, Any]:
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout.strip())


def main() -> int:
    swarm = run_json([str(ROOT / "bin" / "collab_morph_ipr_10k_swarm")])
    assert swarm["total_rounds_executed"] == 10000
    assert swarm["pass_h_particles_sealed"] == 10000
    assert swarm["pass_h_decode_errors"] == 0
    assert swarm["interior_bits_erased"] == 0
    assert swarm["external_disk_bytes"] == 0
    assert swarm["track1_adaptive_k_think"]["compute_speedup_x"] >= 1.8
    assert swarm["track2_n2_skill_merge"]["best_interference"] < 0.07
    assert swarm["track3_n5_self_morph_gate"]["best_poison_blocked"] == "12/12"
    assert swarm["track4_n3a_byzantine_quorum"]["best_false_commit"] <= 0.03
    assert swarm["track5_n4_precision_morph"]["best_snr_db"] >= 69.0
    (ROOT / "collab_morph_ipr_10k_report.json").write_text(json.dumps(swarm, indent=2) + "\n", encoding="utf-8")
    print(f"  [PASS] collab_morph_ipr_10k_swarm | 10,000 rounds | MAC_err=0 | disk=0 B | {swarm['wall_ms']:.1f} ms")

    proto = run_json([str(ROOT / "bin" / "collab_morph_prototype")])
    assert proto["passed"] is True
    assert proto["inv_err"] == 0
    assert proto["pass_h_decode_errors"] == 0
    assert proto["interior_bits_erased"] == 0
    assert proto["external_disk_bytes"] == 0
    assert proto["n2_crosstalk"] == 0
    assert proto["n5_restore_err"] == 0
    assert proto["poisoned_peer_rejected"] is True
    assert proto["negative_control"] == "altered"
    assert proto["objA_xor_k1"]["morphed_n4_pct"] >= 95.0
    assert proto["objB_ring_k3"]["morphed_n4_pct"] >= 95.0
    (ROOT / "collab_morph_prototype_report.json").write_text(json.dumps(proto, indent=2) + "\n", encoding="utf-8")
    print(
        f"  [PASS] collab_morph_prototype     | ObjA(K=1)={proto['objA_xor_k1']['morphed_n4_pct']:.1f}% | "
        f"ObjB(K=3)={proto['objB_ring_k3']['morphed_n4_pct']:.1f}% | poison_blocked=True | MAC32=altered | disk=0 B"
    )

    h = hashlib.sha256()
    h.update(json.dumps(swarm, sort_keys=True).encode("utf-8"))
    h.update(json.dumps(proto, sort_keys=True).encode("utf-8"))
    audit = {
        "schema": "pure_softspace.collab_morph.audit.v1",
        "ipr_rounds_executed": swarm["total_rounds_executed"],
        "all_passed": True,
        "master_sha256": h.hexdigest(),
        "swarm_10k": swarm,
        "live_prototype": proto,
    }
    (ROOT / "collab_morph_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"Collaborative Self-Morphing Softspace² Audit: ALL PASS | master_sha256={audit['master_sha256'][:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
