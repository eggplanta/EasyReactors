import json
import sys
from collections import defaultdict

rows = [json.loads(l) for l in open("/home/daniel/EasyReactors/bench/results.jsonl")]
best = defaultdict(lambda: None)
for r in rows:
    if r["status"] == "ok":
        b = best[r["case"]]
        # objectives are stored in the user's sense; we need direction
        best[r["case"]] = r["obj"] if b is None else (max(b, r["obj"]) if not r["case"].startswith("3CSTR-eq")
                                                       else min(b, r["obj"]))

def gap(r):
    b = best[r["case"]]
    if r["status"] != "ok" or b is None:
        return None
    return abs(r["obj"] - b) / max(abs(b), 1e-300)

score = defaultdict(lambda: {"n": 0, "hit": 0, "time": 0.0, "fail": 0, "sims": 0})
print(f"{'case':24} {'method':22} {'eng':4} {'status':10} {'time':>7} {'sims':>6} {'rel.gap':>9}  x")
for r in sorted(rows, key=lambda r: (r["case"], r["engine"], r.get("time", 1e9))):
    g = gap(r)
    print(f"{r['case']:24} {r['method']:22} {r['engine']:4} {r['status'][:10]:10} {r.get('time', 0):7.2f} "
          f"{r.get('sims', 0):6} {'' if g is None else f'{g:9.1e}'}  {[round(v, 6) for v in r.get('x', [])]}")
    s = score[(r["method"], r["engine"])]
    s["n"] += 1
    s["time"] += r.get("time", 0)
    s["sims"] += r.get("sims", 0)
    if g is not None and g < 1e-6:
        s["hit"] += 1
    if r["status"] != "ok":
        s["fail"] += 1
print()
print(f"{'method':22} {'eng':4} {'hits(<1e-6)':>11} {'fails':>6} {'tot time':>9} {'sims':>7}")
for (m, e), s in sorted(score.items(), key=lambda kv: (-kv[1]["hit"], kv[1]["time"])):
    print(f"{m:22} {e:4} {s['hit']:>5}/{s['n']:<5} {s['fail']:>6} {s['time']:9.1f} {s['sims']:7}")
