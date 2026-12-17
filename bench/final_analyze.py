import json
import math
from collections import defaultdict
from statistics import median

import numpy as np
from scipy.optimize import minimize, minimize_scalar

# Exact references (closed-form kinetics, SI units)

k1, k2 = 0.5 / 3600, 0.2 / 3600
v0, CA0 = 1e-3 / 3600, 2000.0
Vlo, Vhi = 1e-5, 1e-2


def cstr_chain(Vs):
    CA, CB = CA0, 0.0
    for V in Vs:
        t = V / v0
        CA = CA / (1 + k1 * t)
        CB = (CB + k1 * t * CA) / (1 + k2 * t)
    return CA, CB


def pfr(V):
    t = V / v0
    CA = CA0 * math.exp(-k1 * t)
    CB = CA0 * k1 / (k2 - k1) * (math.exp(-k1 * t) - math.exp(-k2 * t))
    return CA, CB, CA0 - CA - CB


def best_box(f, n, starts=40):
    rng = np.random.default_rng(0)
    best = None
    for _ in range(starts):
        z0 = rng.uniform(0, 1, n)
        g = lambda z: f(np.exp(np.log(Vlo) + np.clip(z, 0, 1) * (np.log(Vhi) - np.log(Vlo))))
        r = minimize(g, z0, method="Nelder-Mead", options={"xatol": 1e-13, "fatol": 1e-22, "maxiter": 20000})
        if best is None or r.fun < best:
            best = r.fun
    return -best


def exact_2pfr():
    f = lambda V: -(v0 * (pfr(V)[1] - 0.01 * pfr(V)[2]))
    r = minimize_scalar(f, bounds=(2 * Vlo, 2 * Vhi), method="bounded", options={"xatol": 1e-16})
    return -r.fun


EXACT = {
    "3CSTR-eqsplit(spec)": 3 * (10 ** (1 / 3) - 1) / 0.1,
    "2PFR-series": exact_2pfr(),
    "2CSTR-series": best_box(lambda V: -v0 * cstr_chain(V)[1], 2),
    "3CSTR-series-cost": best_box(lambda V: -(v0 * cstr_chain(V)[1] - 2e-5 * sum(V)), 3),
}
MINIMIZE = {"3CSTR-eqsplit(spec)"}

rows = [json.loads(l) for l in open("/home/daniel/EasyReactors/bench/final.jsonl")]
older = [json.loads(l) for l in open("/home/daniel/EasyReactors/bench/results.jsonl")]
ref = {}
for r in rows + older:
    if r.get("status") != "ok":
        continue
    c = r["case"]
    pick = min if c in MINIMIZE else max
    ref[c] = r["obj"] if c not in ref else pick(ref[c], r["obj"])
kind = {}
for c in ref:
    if c in EXACT:
        kind[c] = "exato"
        ref[c] = EXACT[c]
    else:
        kind[c] = "melhor encontrado"

groups = defaultdict(list)
for r in rows:
    key = (r["case"], "atual (hoje)" if r["engine"] == "base" else r["method"])
    groups[key].append(r)

METHODS = ["atual (hoje)", "current(solve)", "slsqp-1start", "slsqp-ms3", "trust-constr", "cobyqa", "cobyla", "shgo",
           "nelder-mead(penalty)", "DE-coarse+slsqp", "diff-evolution"]
CASES = list(dict.fromkeys(r["case"] for r in rows))
CASES.sort(key=lambda c: list(__import__("bench").CASES).index(c))


def cell(rs):
    ok = [r for r in rs if r["status"] == "ok"]
    if not ok:
        st = rs[0]["status"]
        return "estourou 180 s" if st == "timeout" else st[:12], None, None
    t = median(r["time"] for r in rs)
    errs = [abs(r["obj"] - ref[rs[0]["case"]]) / abs(ref[rs[0]["case"]]) for r in ok]
    e = max(errs)
    bad = len(ok) < len(rs)
    return f"{t:.2f}" + ("*" if bad else ""), e, t


summary = defaultdict(lambda: {"time": 0.0, "fails": 0, "worst": 0.0, "n": 0})
lines = []
for c in CASES:
    lines.append(f"\n### {c}  (referência: {kind[c]} = {ref[c]:.12g})\n")
    lines.append("| método | tempo mediano [s] | erro relativo máx. | simulações |")
    lines.append("|---|---:|---:|---:|")
    for m in METHODS:
        rs = groups.get((c, m))
        if not rs:
            continue
        t, e, tt = cell(rs)
        sims = median(r.get("sims", 0) for r in rs)
        es = "—" if e is None else ("< 1e-12" if e < 1e-12 else f"{e:.1e}")
        lines.append(f"| {m} | {t} | {es} | {sims:.0f} |")
        s = summary[m]
        s["n"] += 1
        s["time"] += tt if tt is not None else 180.0
        if e is None or e > 1e-6:
            s["fails"] += 1
        else:
            s["worst"] = max(s["worst"], e)

lines.append("\n### Resumo (9 cenários)\n")
lines.append("| método | cenários com erro > 1e-6 ou falha | pior erro nos acertos | tempo total [s] |")
lines.append("|---|---:|---:|---:|")
for m in METHODS:
    s = summary[m]
    lines.append(f"| {m} | {s['fails']}/{s['n']} | {s['worst']:.1e} | {s['time']:.1f} |")
open("/home/daniel/EasyReactors/bench/final_tables.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
