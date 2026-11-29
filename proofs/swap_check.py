# Two vessels of the A9 model, M q'' = -k q - kappa (q - q_other). With modes in ratio 3:2
# (kappa = 5k/8), after one period of the slower mode the pair is exactly swapped; with the
# channel closed (kappa = 0) each vessel returns to itself at that same instant.
import math, random
def run(k, kappa, T, x, steps=200000):
    h = T / steps
    def f(s):
        x1, x2, v1, v2 = s
        return (v1, v2, -k*x1 - kappa*(x1 - x2), -k*x2 - kappa*(x2 - x1))
    s = x
    for _ in range(steps):
        a = f(s); b = f(tuple(si + h/2*ai for si, ai in zip(s, a)))
        c = f(tuple(si + h/2*bi for si, bi in zip(s, b))); d = f(tuple(si + h*ci for si, ci in zip(s, c)))
        s = tuple(si + h/6*(ai + 2*bi + 2*ci + di) for si, ai, bi, ci, di in zip(s, a, b, c, d))
    return s
random.seed(7)
k = 0.8; kappa = 5*k/8; T = 2*math.pi/math.sqrt(k)
print(f"k={k} kappa={kappa} modes {math.sqrt(k):.6f} {math.sqrt(k+2*kappa):.6f} ratio {math.sqrt(k+2*kappa)/math.sqrt(k):.12f} T={T:.6f}")
worst_swap = worst_id = 0.0
for _ in range(3):
    x = tuple(random.uniform(-1, 1) for _ in range(4))
    s = run(k, kappa, T, x); want = (x[1], x[0], x[3], x[2])
    worst_swap = max(worst_swap, max(abs(a - b) for a, b in zip(s, want)))
    s0 = run(k, 0.0, T, x)
    worst_id = max(worst_id, max(abs(a - b) for a, b in zip(s0, x)))
print(f"channel open: max |state - swapped start| = {worst_swap:.2e}")
print(f"channel closed: max |state - start| = {worst_id:.2e}")
