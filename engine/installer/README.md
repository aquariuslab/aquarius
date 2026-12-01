# Aquarius Local Distribution & Installer (R09)

Aquarius executes locally on your machine.
Every command (`aq boot`, `aq info`, `aq run`, `aq bench`, `aq serve`, `aq mcp`) invokes the same in-process `AquariusEngineInstance` (`aquarius.runtime.v1`).
Default Linux boot performs a cold reset from the frozen Linux 6.5.12 `Image` and `aquarius_16mb.dtb`.
Zero remote workload calls.

## Preview before installing

Inspect detected host, archive source, SHA-256 verification step, and user-local paths without writing files:

```sh
curl -fsSL https://aquariuslab.org/install.sh -o install.sh
sh install.sh --preview
```

Default installation targets `~/.local/aquarius` and `~/.local/bin` with no elevated privileges (`sudo` is never required).

## Offline installation from checksummed tarball

```sh
sh installer/install.sh \
  --from-tarball release/wave018/aquarius-1.3.0-candidate.tar.gz \
  --checksum-file release/wave018/SHA256SUMS
```

## CLI, local API, and stdio MCP

- `aq info` — prints host detection, active backend mode, Metal probe status, RV32IMA counts (`41,667` core junctions, `671,088,512` Theorem A13 logical RAM junctions at 16 MiB, Pass H `57.585 b/p`, Pass D `16 b/p`), and AQ-8R counts (`180,737` junctions).
- `aq capacity` — prints the passive native comparative registry, lowline/highline capacity realization, and 4-dimension capacity evidence report (`aquarius.capacity-evidence.v1`).
- `aq boot --instructions 200` — cold-boots the frozen Linux 6.5.12 `Image` + `DTB`, verifying canonical state SHA-256 hashes and separating prefix timers from full shell prompt timers (`promptReached: false` until full cold boot completes).
- `aq run --rv32-hex <words>` / `aq run --m1-stride <odd>` / `aq run <file.asm>` — executes RV32IMA, M1 single-sweep Gray-stride, or AQ-8R workloads locally.
- `aq bench --quick` — runs AquariusMark over the actual local runtime (`aquarius.mark.v2`).
- `aq serve --host 127.0.0.1 --port 8787` — starts the local REST API (`/v1/health`, `/v1/info`, `/v1/capacity`, `/v1/boot`, `/v1/advance`, `/v1/submit`, `/v1/memory`, `/v1/bench`, `/v1/openapi.json`).
- `aq mcp` — starts the stdio JSON-RPC 2.0 MCP server (`aquarius_info`, `aquarius_capacity`, `aquarius_cold_boot`, `aquarius_advance`, `aquarius_submit`, `aquarius_memory`, `aquarius_bench`).

## Direct library import

```ts
import {
  createLocalEngineSession,
  startLocalApiServer,
  startStdioMcpServer,
  loadAquariusMark,
} from "aquarius";
```
