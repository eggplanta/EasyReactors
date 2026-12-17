import json
import os
import resource
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, "/home/daniel/EasyReactors/bench")
warnings.filterwarnings("ignore")

import bench

OUT = "/home/daniel/EasyReactors/bench/final.jsonl"
REPEATS = 3
METHODS = ["current(solve)", "slsqp-1start", "slsqp-ms3", "trust-constr", "cobyqa", "cobyla", "shgo",
           "nelder-mead(penalty)", "DE-coarse+slsqp", "diff-evolution"]


def install(engine):
    if engine == "light":
        import easyreactors.reactors.pfr as pfr
        s0 = pfr.PFR.simulate
        pfr.PFR.simulate = lambda self, feed, V=None, n_points=200: s0(self, feed, V, 2)


def task(case, method, engine, rep):
    resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30))
    bench.WALL = 180.0
    install(engine)
    spec = bench.CASES[case]()
    t = time.perf_counter()
    out = {"case": case, "method": method, "engine": engine, "rep": rep}
    try:
        best, x_of, calls, p = bench.method_run(method, spec)
        val, ok, z = best
        sign = -1.0 if p.objective[0] == "maximize" else 1.0
        out.update(time=time.perf_counter() - t, sims=len(p.cache), status="ok" if ok else "infeasible",
                   obj=sign * val, x=[float(v) for v in x_of(z)])
    except Exception as e:
        out.update(time=time.perf_counter() - t,
                   status="timeout" if type(e).__name__ == "Budget" else f"error: {type(e).__name__}: {e}"[:150])
    out["rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return out


if __name__ == "__main__":
    cases = sys.argv[1:] or list(bench.CASES)
    done = set()
    if os.path.exists(OUT):
        done = {(r["case"], r["method"], r["engine"], r["rep"]) for r in map(json.loads, open(OUT))}
    jobs = [(c, m, "light", k) for k in range(REPEATS) for c in cases for m in METHODS]
    jobs += [(c, "current(solve)", "base", k) for k in range(REPEATS) for c in cases]
    jobs = [j for j in jobs if j not in done]
    print(len(done), "done,", len(jobs), "to run", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(2, max_tasks_per_child=1) as ex:
        futs = [ex.submit(task, *j) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            with open(OUT, "a") as fh:
                fh.write(json.dumps(r) + "\n")
            print(f"[{i}/{len(jobs)} {time.perf_counter() - t0:.0f}s] {r['case']:22} {r['method']:20} "
                  f"{r['engine']:5} {r['rep']} {r['status'][:12]:12} {r.get('time', 0):6.1f}s "
                  f"{r['rss_mb']:4.0f}MB obj={r.get('obj')}", flush=True)
