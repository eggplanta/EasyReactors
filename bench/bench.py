import json
import math
import sys
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.optimize import (Bounds, NonlinearConstraint, differential_evolution, dual_annealing, minimize, shgo)

sys.path.insert(0, "/home/daniel/EasyReactors/bench")
warnings.filterwarnings("ignore")

WALL = 90.0


# Cases

def series_rx(k1=0.5, k2=0.2):
    return {"r1": {"equation": "A -> B", "rate": {"model": "power", "k": f"{k1} 1/h", "orders": {"A": 1}}},
            "r2": {"equation": "B -> C", "rate": {"model": "power", "k": f"{k2} 1/h", "orders": {"B": 1}}}}


def feed():
    return {"type": "feed", "v0": "1 L/h", "T": 300, "C": {"A": "2 mol/L"}}


def vary(lo, hi, guess=None):
    d = {"vary": True, "min": lo, "max": hi}
    if guess is not None:
        d["guess"] = guess
    return d


def chain(kinds, sizes, rx, **extra):
    units = {"F": feed()}
    streams, prev = {}, "F"
    for i, (k, v) in enumerate(zip(kinds, sizes), 1):
        units[f"R{i}"] = {"type": k, "V": v}
        streams[f"s{i}"] = [f"{prev}.out", f"R{i}.in"]
        prev = f"R{i}"
    units["P"] = {"type": "product"}
    streams[f"s{len(kinds) + 1}"] = [f"{prev}.out", "P.in"]
    return {"reactions": rx, "units": units, "streams": streams, **extra}


def case_glycol():
    btu = "Btu/lbmol/delta_degF"
    return {
        "thermo": {"Cp": {"A": f"35 {btu}", "B": f"18 {btu}", "C": f"46 {btu}", "M": f"19.5 {btu}"},
                   "T_ref": "68 degF"},
        "reactions": {"r1": {"equation": "A + B -> C", "ref": "A", "dH": "-36400 Btu/lbmol",
                             "rate": {"model": "power", "orders": {"A": 1},
                                      "k": {"A": "16.96e12 1/h", "Ea": "32400 Btu/lbmol"}}}},
        "units": {"F": {"type": "feed", "v0": "326.3 ft^3/h", "T": vary("60 degF", "110 degF"),
                        "F": {"A": "43.04 lbmol/h", "B": "802.8 lbmol/h", "M": "71.87 lbmol/h"}},
                  "R": {"type": "cstr", "V": vary("50 gallon", "600 gallon"), "energy": "adiabatic"},
                  "P": {"type": "product"}},
        "streams": {"s1": ["F.out", "R.in"], "s2": ["R.out", "P.in"]},
        "objective": {"maximize": "overall.X.A - 0.05*units.R.V"},
        "constraints": [{"var": "streams.s2.T", "max": "615 degF"}],
    }


def case_pbr():
    k = 0.00392 / 101325
    return {"reactions": {"r1": {"equation": "A + 0.5B -> C", "ref": "A", "catalytic": True,
                                 "rate": {"model": "power", "k": k, "orders": {"A": 1 / 3, "B": 2 / 3},
                                          "basis": "P"}}},
            "units": {"F": {"type": "feed", "phase": "gas", "T": "260 degC", "P": vary("4 atm", "20 atm"),
                            "F": {"A": 0.1362, "B": 0.0681, "I": 0.256}},
                      "R": {"type": "pbr", "W": vary("1 kg", "25 kg"), "alpha": "0.0367 1/kg"},
                      "P": {"type": "product"}},
            "streams": {"s1": ["F.out", "R.in"], "s2": ["R.out", "P.in"]},
            "objective": {"maximize": "overall.X.A - 0.005*units.R.W"},
            "constraints": [{"var": "streams.s2.P", "min": "3 atm"}]}


def case_recycle():
    return {"reactions": series_rx(),
            "units": {"F": feed(), "M": {"type": "mixer"}, "R1": {"type": "pfr", "V": vary("0.01 L", "10 L")},
                      "S": {"type": "splitter", "fractions": {"rec": vary(0.0, 0.9), "out": None}},
                      "P": {"type": "product"}},
            "streams": {"s1": ["F.out", "M.in1"], "s2": ["M.out", "R1.in"], "s3": ["R1.out", "S.in"],
                        "s4": ["S.rec", "M.in2"], "s5": ["S.out", "P.in"]},
            "objective": {"maximize": "streams.s5.F.B"}}


def parallel_rx():
    return {"r1": {"equation": "A -> B", "rate": {"model": "power", "k": "1 1/h", "orders": {"A": 1}}},
            "r2": {"equation": "A -> C", "rate": {"model": "power", "k": "0.5 L/mol/h", "orders": {"A": 2}}}}


def case_equal_split():
    k, X = 0.1, 0.9
    rx = {"r1": {"equation": "A -> B", "rate": {"model": "power", "k": k, "orders": {"A": 1}}}}
    return {"reactions": rx,
            "units": {"F": {"type": "feed", "v0": 1, "T": 300, "C": {"A": 1}},
                      "R1": {"type": "cstr", "V": vary(1, 200)}, "R2": {"type": "cstr", "V": vary(1, 200)},
                      "R3": {"type": "cstr", "V": {"unknown": True, "min": 1, "max": 400}}, "P": {"type": "product"}},
            "streams": {"s1": ["F.out", "R1.in"], "s2": ["R1.out", "R2.in"], "s3": ["R2.out", "R3.in"],
                        "s4": ["R3.out", "P.in"]},
            "specs": [{"var": "overall.X.A", "value": X}],
            "objective": {"minimize": "units.R1.V + units.R2.V + units.R3.V"}}


CASES = {
    "2PFR-series": lambda: chain(["pfr", "pfr"], [vary("0.01 L", "10 L")] * 2, series_rx(),
                                 objective={"maximize": "streams.s3.F.B - 0.01*streams.s3.F.C"}),
    "2CSTR-series": lambda: chain(["cstr", "cstr"], [vary("0.01 L", "10 L")] * 2, series_rx(),
                                  objective={"maximize": "streams.s3.F.B"}),
    "3CSTR-eqsplit(spec)": case_equal_split,
    "PFR+CSTR-constr": lambda: chain(["pfr", "cstr"], [vary("0.01 L", "10 L")] * 2, series_rx(),
                                     objective={"maximize": "streams.s3.F.B"},
                                     constraints=[{"var": "overall.X.A", "max": 0.8}]),
    "PFR-recycle": case_recycle,
    "PBR-gas-dP": case_pbr,
    "CSTR+PFR-parallel": lambda: chain(["cstr", "pfr"], [vary("0.01 L", "20 L")] * 2, parallel_rx(),
                                       objective={"maximize": "streams.s3.F.B - 0.3*streams.s3.F.C"}),
    "3CSTR-series-cost": lambda: chain(["cstr"] * 3, [vary("0.01 L", "10 L")] * 3, series_rx(),
                                       objective={"maximize": "streams.s4.F.B - 2e-5*(units.R1.V + units.R2.V + units.R3.V)"}),
    "adiabatic-CSTR-glycol": case_glycol,
}

# Exact references where known
EXACT = {"3CSTR-eqsplit(spec)": 3 * (10 ** (1 / 3) - 1) / 0.1}


# Engine variants

def install(engine):
    if engine == "fast":
        import vms
        vms.install()
        import easyreactors.reactors.pfr as pfr
        s0 = pfr.PFR.simulate
        pfr.PFR.simulate = lambda self, feed, V=None, n_points=200: s0(self, feed, V, 2)


# Harness

class Budget(Exception):
    pass


def harness(spec):
    from easyreactors.flowsheet.solve import Problem
    p = Problem(spec)
    vs = p.vars
    sense, expr = p.objective
    sign = -1.0 if sense == "maximize" else 1.0
    t0 = time.perf_counter()
    calls = [0]

    def x_of(z):
        return np.array([v.from_unit(float(np.clip(zi, 0, 1))) for v, zi in zip(vs, z)])

    def run(z):
        calls[0] += 1
        if time.perf_counter() - t0 > WALL:
            raise Budget
        return p.run(x_of(z))

    def f(z):
        r = run(z)
        return np.inf if r is None else sign * expr(r)

    def eq(z):
        r = p.residuals(x_of(z)) if run(z) is not None else None
        return np.full(len(p.specs), -1.0) if r is None else r

    def ineq(z):
        r = run(z)
        if r is None:
            return -np.ones(2 * len(p.constraints))
        out = []
        for c in p.constraints:
            val, s = c["expr"](r), abs(c.get("min", 0.0)) or abs(c.get("max", 0.0)) or 1.0
            out += [(val - c["min"]) / s if "min" in c else 1.0, (c["max"] - val) / s if "max" in c else 1.0]
        return np.array(out)

    z_mid = np.array([v.to_unit(v.guess) if v.guess is not None else 0.5 for v in vs])
    f0 = f(z_mid)
    scale = abs(f0) if np.isfinite(f0) and f0 != 0 else 1.0

    def fs(z):
        v = f(z)
        return 1e6 if not np.isfinite(v) else v / scale

    def violation(z):
        v = 0.0
        if p.specs:
            v += float(np.sum(np.abs(eq(z))))
        if p.constraints:
            v += float(np.sum(np.maximum(-ineq(z), 0)))
        return v

    def penal(z, mu=1e3):
        return fs(z) + mu * violation(z) ** 2 + (mu * violation(z) if violation(z) > 0 else 0)

    cons_d = ([{"type": "eq", "fun": eq}] if p.specs else []) + \
             ([{"type": "ineq", "fun": ineq}] if p.constraints else [])
    cons_nl = ([NonlinearConstraint(eq, 0, 0)] if p.specs else []) + \
              ([NonlinearConstraint(ineq, 0, np.inf)] if p.constraints else [])
    n = len(vs)
    feasible = lambda z: (not p.specs or np.abs(eq(z)).max() < 1e-6) and \
                         (not p.constraints or ineq(z).min() > -1e-6)
    return p, n, z_mid, f, fs, penal, cons_d, cons_nl, feasible, x_of, calls


def sobol(n, k):
    from scipy.stats import qmc
    return list(qmc.Sobol(n, seed=0).random(k))


def method_run(name, spec):
    p, n, z_mid, f, fs, penal, cons_d, cons_nl, feasible, x_of, calls = harness(spec)
    B = [(0, 1)] * n
    has_cons = bool(cons_d)

    def slsqp(z0):
        return minimize(fs, z0, method="SLSQP", bounds=B, constraints=cons_d,
                        options={"ftol": 1e-12, "maxiter": 300}).x

    cands = []
    if name == "current(solve)":
        r = p.solve()
        z = np.array([v.to_unit(r["variables"][v.name]["value"]) for v in p.vars])
        cands = [z]
    elif name == "slsqp-1start":
        cands = [slsqp(z_mid)]
    elif name == "slsqp-ms3":
        cands = [slsqp(z) for z in [z_mid] + sobol(n, 2)]
    elif name == "slsqp-ms9":
        cands = [slsqp(z) for z in [z_mid] + sobol(n, 8)]
    elif name == "trust-constr":
        cands = [minimize(fs, z_mid, method="trust-constr", bounds=Bounds(0, 1), constraints=cons_nl,
                          options={"xtol": 1e-10, "gtol": 1e-10, "maxiter": 300}).x]
    elif name == "cobyqa":
        cands = [minimize(fs, z_mid, method="COBYQA", bounds=Bounds(0, 1), constraints=cons_nl,
                          options={"maxfev": 600, "final_tr_radius": 1e-9}).x]
    elif name == "cobyla":
        cands = [minimize(fs, z_mid, method="COBYLA", bounds=Bounds(0, 1), constraints=cons_d,
                          options={"maxiter": 600, "tol": 1e-10}).x]
    elif name == "powell(penalty)":
        cands = [minimize(penal, z_mid, method="Powell", bounds=B, options={"xtol": 1e-9, "ftol": 1e-12}).x]
    elif name == "nelder-mead(penalty)":
        cands = [minimize(penal, z_mid, method="Nelder-Mead", bounds=B,
                          options={"xatol": 1e-9, "fatol": 1e-12, "maxfev": 1500}).x]
    elif name == "lbfgsb(penalty)":
        cands = [minimize(penal, z_mid, method="L-BFGS-B", bounds=B, options={"ftol": 1e-14}).x]
    elif name == "diff-evolution":
        cands = [differential_evolution(fs, B, constraints=cons_nl, seed=0, maxiter=60, popsize=8, tol=1e-8,
                                        polish=True).x]
    elif name == "DE-coarse+slsqp":
        z = differential_evolution(fs, B, constraints=cons_nl, seed=0, maxiter=8, popsize=6, polish=False).x
        cands = [slsqp(z)]
    elif name == "dual-annealing":
        cands = [dual_annealing(penal, B, seed=0, maxfun=1500).x]
    elif name == "shgo":
        cands = [shgo(fs, B, constraints=cons_d or None, n=32, sampling_method="sobol").x]
    elif name == "grid+slsqp":
        k = 7 if n <= 2 else 4
        g = np.stack(np.meshgrid(*[np.linspace(0.02, 0.98, k)] * n), -1).reshape(-1, n)
        vals = [penal(z) for z in g]
        best = [g[i] for i in np.argsort(vals)[:2]]
        cands = [slsqp(z) for z in best]
    best = None
    for z in cands:
        z = np.clip(np.asarray(z, float), 0, 1)
        val = f(z)
        ok = bool(feasible(z))
        if np.isfinite(val) and (best is None or (ok, -val) > (best[1], -best[0])):
            best = (val, ok, z)
    return best, x_of, calls, p


def task(case, method, engine):
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30))
    install(engine)
    spec = CASES[case]()
    t = time.perf_counter()
    out = {"case": case, "method": method, "engine": engine}
    try:
        best, x_of, calls, p = method_run(method, spec)
        out.update(time=time.perf_counter() - t, calls=calls[0], sims=len(p.cache))
        if best is None:
            out["status"] = "no result"
        else:
            val, ok, z = best
            sign = -1.0 if p.objective[0] == "maximize" else 1.0
            out.update(status="ok" if ok else "infeasible", obj=sign * val,
                       x=[float(v) for v in x_of(z)], vars=[v.name for v in p.vars])
    except Exception as e:
        out.update(time=time.perf_counter() - t, status="timeout" if type(e).__name__ == "Budget"
                   else f"error: {type(e).__name__}: {e}"[:200])
        if out["status"].startswith("error"):
            out["tb"] = traceback.format_exc()[-800:]
    import resource
    out["rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return out


METHODS = ["current(solve)", "slsqp-1start", "slsqp-ms3", "slsqp-ms9", "trust-constr", "cobyqa", "cobyla",
           "powell(penalty)", "nelder-mead(penalty)", "lbfgsb(penalty)", "diff-evolution", "DE-coarse+slsqp",
           "dual-annealing", "shgo", "grid+slsqp"]
BASE_METHODS = ["current(solve)", "slsqp-1start", "cobyqa", "DE-coarse+slsqp"]

if __name__ == "__main__":
    jobs = [(c, m, "fast") for c in CASES for m in METHODS] + [(c, m, "base") for c in CASES for m in BASE_METHODS]
    if len(sys.argv) > 1:
        jobs = [j for j in jobs if j[0] in sys.argv[1:]]
    out_path = "/home/daniel/EasyReactors/bench/results.jsonl"
    import os
    old = [json.loads(l) for l in open(out_path)] if os.path.exists(out_path) else []
    pass
    with open(out_path, "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in old)
    done = {(r["case"], r["method"], r["engine"]) for r in old}
    jobs = [j for j in jobs if j not in done]
    print(len(done), "done,", len(jobs), "to run", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(2, max_tasks_per_child=1) as ex:
        futs = [ex.submit(task, *j) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            with open(out_path, "a") as fh:
                fh.write(json.dumps(r) + "\n")
            print(f"[{i}/{len(jobs)} {time.perf_counter() - t0:.0f}s] {r['case']:24} {r['method']:22} "
                  f"{r['engine']:4} {r['status'][:30]:12} {r.get('time', 0):6.1f}s {r.get('rss_mb', 0):5.0f}MB obj={r.get('obj')}", flush=True)
