#!/usr/bin/env python3
"""oracle.py -- independent boundary oracle for F_2 matrix-multiplication certificates.

Shares no code with stone.h, athanor.c or model.py.  A certificate holds a
rank-R bilinear scheme for <M,K,N>:  for A (M x K) and B (K x N) over F_2,

    m_r = <u_r, vec(A)> * <v_r, vec(B)>        r = 0 .. R-1
    vec(C) = sum_r m_r * w_r

with bit i*K+k of u addressing A[i][k], bit k*N+j of v addressing B[k][j] and
bit i*N+j of w addressing C[i][j].

Three checks, each by explicit matrix arithmetic:

  1. every pair of basis matrices (E_ik, E_k'j): the scheme's product equals the
     schoolbook product.  The scheme is bilinear, so agreement on all basis
     pairs is the identity for every input.
  2. seeded random dense matrices, scheme product against schoolbook product.
  3. SHA-256 of the canonical payload json.dumps({M,K,N,rank,u,v,w}) against
     the sealed "sha256" field.

    oracle.py CERT.json ...                      exit status 0 when every certificate passes
    oracle.py --negative-control CERT.json ...   alters one register bit of each certificate in
                                                 memory; exit status 0 when every alteration is reported

Pure standard library, Python 3.8+.
"""
import hashlib
import json
import random
import sys

DENSE_TRIALS = 64


def schoolbook(A, B, M, K, N):
    return [[sum(A[i][k] & B[k][j] for k in range(K)) & 1 for j in range(N)] for i in range(M)]


def vec(X, rows, cols):
    """Row-major bit vector of a 0/1 matrix."""
    x = 0
    for i in range(rows):
        for j in range(cols):
            if X[i][j]:
                x |= 1 << (i * cols + j)
    return x


def parity(x):
    return bin(x).count("1") & 1


def scheme_product(u, v, w, a, b):
    c = 0
    for ur, vr, wr in zip(u, v, w):
        if parity(ur & a) and parity(vr & b):
            c ^= wr
    return c


def check(path, negative=False):
    with open(path) as f:
        cert = json.load(f)
    M, K, N = int(cert["M"]), int(cert["K"]), int(cert["N"])
    u, v, w = [int(x) for x in cert["u"]], [int(x) for x in cert["v"]], [int(x) for x in cert["w"]]
    if negative and w:
        w[0] ^= 1  # negative control: one altered register bit, which the checks below must report
    R = len(u)
    problems = []
    if not (len(v) == R and len(w) == R):
        problems.append("register banks differ in length")
    if "rank" in cert and int(cert["rank"]) != R:
        problems.append("rank field %s against %d terms" % (cert["rank"], R))
    if any(x <= 0 or x >> (M * K) for x in u) or any(x <= 0 or x >> (K * N) for x in v) or any(x <= 0 or x >> (M * N) for x in w):
        problems.append("a register lies outside its bank or is zero")

    # 1. all basis pairs
    basis_bad = 0
    for i in range(M):
        for k in range(K):
            A = [[int((r, c) == (i, k)) for c in range(K)] for r in range(M)]
            a = vec(A, M, K)
            for k2 in range(K):
                for j in range(N):
                    B = [[int((r, c) == (k2, j)) for c in range(N)] for r in range(K)]
                    want = vec(schoolbook(A, B, M, K, N), M, N)
                    basis_bad += scheme_product(u, v, w, a, vec(B, K, N)) != want
    # 2. dense trials
    rng = random.Random(0x5EA1ED0C)
    dense_bad = 0
    for _ in range(DENSE_TRIALS):
        A = [[rng.getrandbits(1) for _ in range(K)] for _ in range(M)]
        B = [[rng.getrandbits(1) for _ in range(N)] for _ in range(K)]
        want = vec(schoolbook(A, B, M, K, N), M, N)
        dense_bad += scheme_product(u, v, w, vec(A, M, K), vec(B, K, N)) != want
    # 3. canonical digest
    payload = json.dumps({"M": M, "K": K, "N": N, "rank": R, "u": u, "v": v, "w": w}, separators=(",", ":"))
    sha = hashlib.sha256(payload.encode()).hexdigest()
    sealed = cert.get("sha256")
    sha_err = int(sealed is not None and sealed != sha)

    ok = not problems and basis_bad == 0 and dense_bad == 0 and sha_err == 0
    if negative:
        reported = basis_bad > 0 and (sealed is None or sha_err == 1)
        print("[%s] negative_control %s: 1 altered register bit -> basis pairs %d/%d | dense trials %d/%d | sha256_err=%d" % (
            "PASS" if reported else "FAIL", path, M * K * K * N - basis_bad, M * K * K * N,
            DENSE_TRIALS - dense_bad, DENSE_TRIALS, sha_err))
        return reported
    print("[%s] %s: <%d,%d,%d> rank %d over F_2 (schoolbook %d) | basis pairs %d/%d | dense trials %d/%d | sha256_err=%d | %s%s" % (
        "PASS" if ok else "FAIL", path, M, K, N, R, M * K * N,
        M * K * K * N - basis_bad, M * K * K * N, DENSE_TRIALS - dense_bad, DENSE_TRIALS, sha_err, sha,
        "" if not problems else " | " + "; ".join(problems)))
    return ok


def main(argv):
    negative = bool(argv) and argv[0] == "--negative-control"
    paths = argv[1:] if negative else argv
    if not paths:
        print("usage: oracle.py [--negative-control] CERT.json ...", file=sys.stderr)
        return 2
    results = [check(p, negative) for p in paths]
    if negative:
        print("oracle negative control: %d altered certificates, %d reported -> %s" % (
            len(results), sum(results), "ORACLE CONTROL PASS" if all(results) else "ORACLE CONTROL FAIL"))
    else:
        print("oracle: %d certificates, %d pass -> %s" % (len(results), sum(results), "ORACLE PASS" if all(results) else "ORACLE FAIL"))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
