import inspect
import sys
import time
import warnings

sys.path.insert(0, "/home/daniel/EasyReactors/bench")
warnings.filterwarnings("ignore")

import easyreactors.flowsheet.graph as graph

import bench

ORIG = graph.Flowsheet._solve_tears
LAST = {}
stats = {"iters": 0, "sims": 0}


def warm_version():
    src = inspect.getsource(ORIG)
    src = src.replace("last = {t: tmpl for t in self.tears}",
                      "last = dict(LAST.get((tuple(self.tears), tuple(self.species))) or {t: tmpl for t in self.tears})")
    src = src.replace("for _ in range(5):",
                      "for _ in range(0 if (tuple(self.tears), tuple(self.species)) in LAST else 5):")
    src = src.replace('return unpack(x), {', 'LAST[(tuple(self.tears), tuple(self.species))] = unpack(x)\n        return unpack(x), {')
    ns = {}
    g = dict(graph.__dict__, LAST=LAST)
    exec("\n".join(l[4:] for l in src.splitlines()), g, ns)
    return ns["_solve_tears"]


def counting(fn):
    def wrapped(self, tol):
        out, info = fn(self, tol)
        stats["iters"] += info["iterations"]
        stats["sims"] += 1
        return out, info
    return wrapped


def run(case, method):
    stats.update(iters=0, sims=0)
    t = time.perf_counter()
    best, x_of, calls, p = bench.method_run(method, bench.CASES[case]())
    return time.perf_counter() - t, len(p.cache), -best[0] if p.objective[0] == "maximize" else best[0], \
        [float(v) for v in x_of(best[2])]


if __name__ == "__main__":
    bench.WALL = 600
    bench.install("fast")
    methods = ["slsqp-1start", "slsqp-ms3", "cobyqa", "current(solve)"]
    for label, fn in (("cold", counting(ORIG)), ("warm", counting(warm_version()))):
        graph.Flowsheet._solve_tears = fn
        for m in methods:
            LAST.clear()
            dt, n, v, x = run("PFR-recycle", m)
            print(f"{label} {m:16} {dt:6.2f}s sims={n:4} G-evals/sim={stats['iters'] / max(stats['sims'], 1):5.1f} "
                  f"obj={v:.12g} x={[round(a, 6) for a in x]}", flush=True)
