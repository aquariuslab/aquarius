# security policy

## supported versions

```text
version     support
──────────────────────────────────────────────────────────────
1.4.x       active security fixes
< 1.4.0     upgrade to 1.4.x
```

## execution and installer model

- user-local installation into `~/.local` with zero `sudo` requirement.
- offline checksummed tarball verification via `SHA256SUMS`.
- browser shell execution is locally airgapped for guests and mediated through `httpc` conjugate authority proofs for authenticated sessions.

## reporting a vulnerability

report security issues privately through GitHub private vulnerability reporting on this repository or via `security@aquariuslab.org`.
