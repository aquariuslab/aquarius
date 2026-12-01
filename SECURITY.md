# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| 1.3.x | Yes |
| < 1.3.0 | Security fixes via upgrade to 1.3.x |

## Execution & Installer Security Model

- **Local-only execution:** `aq`, `libaquarius`, the Python SDK, `aq serve` (`127.0.0.1` default), and `aq mcp` (stdio JSON-RPC 2.0) execute strictly on the user's local hardware with zero outbound workload telemetry.
- **Fail-closed release verification:** `installer/install.sh` verifies the SHA-256 digest of the release tarball and rejects unsafe path or special-file entries before unpacking into `~/.local`. It never invokes `sudo` by default and never modifies user shell configuration files.
- **Fail-closed backend routing:** Explicit hardware backend requests (`--backend metal --no-fallback`, `--backend cuda --no-fallback`) fail closed rather than silently substituting CPU execution.

## Reporting a Vulnerability

Please report security issues privately through GitHub Security Advisories on `https://github.com/aquariuslab/aquarius/security/advisories` rather than opening a public issue before a fix is available.
