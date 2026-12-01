#!/usr/bin/env python3
"""Standalone Native Host Python Application Integrated with Aquarius (`S07`/`S15`)."""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bindings" / "python"))

from aquarius import AquariusEngine  # noqa: E402


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 65536
    with AquariusEngine(backend="auto") as aq:
        info = aq.info()
        payload = aq.build_seeded_payload(n)
        _, stats_cold = aq.submit_stacked_v2(n, payload)
        out_words, stats_warm = aq.submit_stacked_v2(n, payload)

        # Arbitrary 500-element application workload alongside standard Python math
        init_words = [(3 + (i & 255)) | (((5 + i) & 255) << 8) for i in range(500)]
        disc_in = [
            ((i * 11 % 1048571))
            | (((i * 17 % 262139)) << 20)
            | (((i * 23 % 1048573)) << 38)
            | ((i % 12) << 58)
            for i in range(500)
        ]
        batch = aq.accelerate_modular_batch(init_words, disc_in, fib_ticks=256, crt_steps=10**15, odd_stride=1000001)
        host_post = sum(g ^ f for g, f in zip(batch["gray20"], batch["fib_ab"]))

        print(json.dumps({
            "ok": True,
            "app": "native_python_app",
            "info": info,
            "nElements": n,
            "digest64": stats_warm.output_digest64,
            "firstWordHex": f"0x{out_words[0]:08x}",
            "coldWallMs": round(stats_cold.wall_ms, 4),
            "warmGpuMs": round(stats_warm.stacked_gpu_ms, 4),
            "warmWallMs": round(stats_warm.wall_ms, 4),
            "appBatchCount": batch["count"],
            "hostPostChecksum": host_post,
            "pid": os.getpid(),
        }))


if __name__ == "__main__":
    main()
