import sys
import time
import warnings

import numpy as np
from scipy.optimize import root
from scipy.stats import qmc

sys.path.insert(0, "/home/daniel/EasyReactors/bench")
warnings.filterwarnings("ignore")

import easyreactors.reactors.cstr as cstr
from easyreactors.core import PowerLaw, Reaction, ReactionSet
from easyreactors.reactors import CSTR, Stream
import vms

rng = np.random.default_rng(7)
U = rng.uniform


def system(kind):
    if kind == "series-1st":
        return [Reaction("A -> B", PowerLaw(U(.05, 2), {"A": 1})), Reaction("B -> C", PowerLaw(U(.05, 2), {"B": 1}))]
    if kind == "parallel-frac":
        return [Reaction("A -> B", PowerLaw(U(.05, 2), {"A": U(.5, 2)})),
                Reaction("A -> C", PowerLaw(U(1e-4, 1e-2), {"A": 2}))]
    if kind == "autocatalytic":
        return [Reaction("A + 2B -> 3B", PowerLaw(10 ** U(-7, -4), {"A": 1, "B": 2}), ref="A"),
                Reaction("B -> C", PowerLaw(10 ** U(-3, 0), {"B": 1}))]
    if kind == "inhibition":
        return [Reaction("A -> B", PowerLaw(U(.1, 5), {"A": -1})),
                Reaction("A + B -> C", PowerLaw(U(1e-4, 1e-2), {"A": 1, "B": 1}), ref="A")]
    if kind == "3rx-network":
        return [Reaction("A -> B", PowerLaw(U(.05, 2), {"A": 1})), Reaction("B -> C", PowerLaw(U(.05, 2), {"B": 1})),
                Reaction("A + B -> D", PowerLaw(U(1e-4, 1e-2), {"A": 1, "B": 1}), ref="A")]
    raise KeyError(kind)


KINDS = ["series-1st", "parallel-frac", "autocatalytic", "inhibition", "3rx-network", "multi-autocat", "multi-inhib"]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
cases = []
for kind in KINDS[:5]:
    for _ in range(N):
        C = {"A": U(500, 5000), "B": U(0, 500) if kind == "autocatalytic" else U(0, 50)}
        cases.append((kind, ReactionSet(system(kind)), Stream.liquid(1e-3, 300, C=C), float(10 ** U(-3.5, -0.5))))


def n_states(rs, f, V):
    try:
        return len(CSTR(rs).steady_states(f, V).states)
    except Exception:
        return 0


# Rejection-sample systems that do have several steady states
for kind, base in (("multi-autocat", "autocatalytic"), ("multi-inhib", "inhibition")):
    got, tries = 0, 0
    while got < N // 2 and tries < 4000:
        tries += 1
        rs = ReactionSet(system(base))
        C = {"A": U(500, 5000), "B": U(0, 50)}
        f, V = Stream.liquid(1e-3, 300, C=C), float(10 ** U(-4, 0))
        if n_states(rs, f, V) > 1:
            cases.append((kind, rs, f, V)); got += 1
    print(kind, "found", got, "in", tries, "tries", flush=True)


# Strategies for cstr._multistart(g, bounds, F0, nu, scale, starts)

orig_ms = cstr._multistart


def solve_from(g, p, F0, nu, scale):
    try:
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sol = root(lambda xi: g(xi) / scale, p, method="hybr", tol=1e-12)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    if np.all(np.isfinite(sol.fun)) and np.abs(sol.fun).max() < 1e-9 and (F0 + nu.T @ sol.x >= -1e-9 * scale).all():
        return sol.x
    return None


def starts_of(bounds, F0, nu, scale, starts):
    lo = np.array([b[0] for b in bounds]); hi = np.array([b[1] for b in bounds])
    pts = qmc.scale(qmc.Sobol(len(bounds), seed=0).random(starts), lo, np.maximum(hi, lo + 1e-300))
    pts = np.vstack([np.zeros(len(bounds)), pts])
    return [p for p in pts if (F0 + nu.T @ p >= -1e-12 * scale).all()], lo, hi


def fixed(n):
    return lambda g, b, F0, nu, s, st: orig_ms(g, b, F0, nu, s, n)


def early_stop(g, bounds, F0, nu, scale, starts, patience=6, minimum=8):
    pts, lo, hi = starts_of(bounds, F0, nu, scale, starts)
    span = max(np.abs(hi - lo).max(), scale * 1e-12)
    found, stale = [], 0
    for i, p in enumerate(pts):
        x = solve_from(g, p, F0, nu, scale)
        new = x is not None and all(np.abs(x - o).max() > 1e-6 * span for o in found)
        if new:
            found.append(x); stale = 0
        else:
            stale += 1
        if i + 1 >= minimum and stale >= patience:
            break
    return cstr._dedupe(found, span)


def seeded_dedupe(g, bounds, F0, nu, scale, starts):
    # skip a start once a cheap 2-step check shows it heads to a known root
    pts, lo, hi = starts_of(bounds, F0, nu, scale, starts)
    span = max(np.abs(hi - lo).max(), scale * 1e-12)
    found = []
    for p in pts:
        x = solve_from(g, p, F0, nu, scale)
        if x is not None:
            found.append(x)
    return cstr._dedupe(found, span)


STRATS = {"hybr-32 (atual)": orig_ms, "hybr-64": fixed(64), "hybr-128": fixed(128), "hybr-16": fixed(16), "hybr-8": fixed(8),
          "early-stop(6)": early_stop, "batched-newton": None}


def states(rs, f, V):
    ss = CSTR(rs).steady_states(f, V)
    return sorted(tuple(s.outlet.F[k] for k in sorted(s.outlet.F)) for s in ss.states), list(ss.stable)


def run_all(name):
    out, times = [], {k: 0.0 for k in KINDS}
    for kind, rs, f, V in cases:
        t = time.perf_counter()
        try:
            out.append(states(rs, f, V))
        except Exception as e:
            out.append(("err", type(e).__name__))
        times[kind] += time.perf_counter() - t
    return out, times


def same(a, b):
    if a[0] == "err" or b[0] == "err":
        return a == b
    return len(a[0]) == len(b[0]) and all(np.allclose(x, y, rtol=1e-5, atol=1e-6) for x, y in zip(a[0], b[0]))


REF = sys.argv[2] if len(s := sys.argv) > 2 else "hybr-32 (atual)"
if len(sys.argv) > 3:
    STRATS = {k: v for k, v in STRATS.items() if k in sys.argv[3].split(",")}
results = {}
cstr._multistart = orig_ms
run_all("warmup")
for name, fn in STRATS.items():
    if fn is None:
        vms.install()
    else:
        cstr._multistart = fn
    results[name] = run_all(name)

ref = results[REF][0]
print(f"{N} systems per kind; multiple steady states (reference): " +
      ", ".join(f"{k}={sum(1 for (kk, *_), r in zip(cases, ref) if kk == k and r[0] != 'err' and len(r[0]) > 1)}"
                for k in KINDS))
print(f"{'strategy':18} " + " ".join(f"{k[:13]:>14}" for k in KINDS) + f" {'total':>7}  missed(n)")
for name, (res, times) in results.items():
    miss = {k: 0 for k in KINDS}
    for (kind, *_), a, b in zip(cases, ref, res):
        if not same(a, b):
            miss[kind] += 1
    print(f"{name:18} " + " ".join(f"{times[k]:9.2f}s/{miss[k]:<3}" for k in KINDS) +
          f" {sum(times.values()):6.2f}s  {sum(miss.values())}")
