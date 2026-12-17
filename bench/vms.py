import warnings
import numpy as np
from scipy.optimize import root
from scipy.stats import qmc
import easyreactors.reactors.cstr as cstr

def batched_newton(g_many, P, F0, nu, scale, iters=60):
    X = P.copy()
    m, nr = X.shape
    dead = np.zeros(m, bool)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        G = g_many(X)
        dead |= ~np.isfinite(G).all(axis=1)
        for _ in range(iters):
            nrm = np.sqrt((G ** 2).sum(axis=1)) / scale
            live = ~dead & (nrm > 1e-12)
            if not live.any():
                break
            idx = np.flatnonzero(live)
            Xl, Gl = X[idx], G[idx]
            J = np.empty((len(idx), nr, nr))
            for k in range(nr):
                h = 1e-7 * np.maximum(np.abs(Xl[:, k]), 1e-6 * scale)
                Xp = Xl.copy(); Xp[:, k] += h
                J[:, :, k] = (g_many(Xp) - Gl) / h[:, None]
            bad_j = ~np.isfinite(J).all(axis=(1, 2)) | (np.abs(np.linalg.det(np.where(np.isfinite(J), J, 0))) < 1e-300)
            J[bad_j] = np.eye(nr)
            dX = np.linalg.solve(J, -Gl[..., None])[..., 0]
            dX[bad_j] = 0
            Fl = F0 + Xl @ nu
            dF = dX @ nu
            with np.errstate(divide="ignore", invalid="ignore"):
                lim = np.where(dF < 0, -np.maximum(Fl, 0) / dF, np.inf).min(axis=1)
            t = np.minimum(1.0, 0.995 * lim)
            done = bad_j | (t <= 0)
            Xn, Gn = Xl.copy(), Gl.copy()
            n0 = (Gl ** 2).sum(axis=1)
            for _ in range(20):
                todo = np.flatnonzero(~done)
                if not len(todo):
                    break
                Xt = Xl[todo] + t[todo, None] * dX[todo]
                Gt = g_many(Xt)
                ok = (F0 + Xt @ nu >= -1e-12 * scale).all(axis=1) & np.isfinite(Gt).all(axis=1) & \
                     ((Gt ** 2).sum(axis=1) < (1 - 1e-4 * t[todo]) * n0[todo])
                acc = todo[ok]
                Xn[acc], Gn[acc] = Xt[ok], Gt[ok]
                done[acc] = True
                t[todo[~ok]] *= 0.5
            moved = done & ~bad_j
            dead[idx[~moved]] = True
            X[idx[moved]], G[idx[moved]] = Xn[moved], Gn[moved]
    return X, G


def _multistart(g, bounds, F0, nu, scale, starts, g_many=None):
    lo = np.array([b[0] for b in bounds]); hi = np.array([b[1] for b in bounds])
    pts = qmc.scale(qmc.Sobol(len(bounds), seed=0).random(starts), lo, np.maximum(hi, lo + 1e-300))
    pts = np.vstack([np.zeros(len(bounds)), pts])
    pts = np.array([p for p in pts if (F0 + nu.T @ p >= -1e-12 * scale).all()])
    seeds = list(pts)
    if g_many is not None:
        try:
            X, G = batched_newton(g_many, pts, F0, nu, scale)
            conv = np.isfinite(G).all(axis=1) & (np.abs(G).max(axis=1) / scale < 1e-9)
            seeds = cstr._dedupe(list(X[conv]), max(np.abs(hi - lo).max(), scale * 1e-12)) + list(pts[~conv])
        except Exception:
            seeds = list(pts)
    found = []
    for p in seeds:
        try:
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sol = root(lambda xi: g(xi) / scale, p, method="hybr", tol=1e-12)
        except (ValueError, ZeroDivisionError, OverflowError):
            continue
        if (np.all(np.isfinite(sol.fun)) and np.abs(sol.fun).max() < 1e-9
                and (F0 + nu.T @ sol.x >= -1e-9 * scale).all()):
            found.append(sol.x)
    return cstr._dedupe(found, max(np.abs(hi - lo).max(), scale * 1e-12))

def install():
    src = cstr.CSTR._iso_states
    def _iso_states(self, feed, V, n=400, starts=32):
        rxns = self.reactions
        species, F0, rate = cstr.flow_setup(rxns, feed, self.rho_b)
        rho = None if self.rho_b is None else cstr.to_si(self.rho_b, "kg/m^3")
        nu = np.array([[rx.nu.get(s, 0.0) for s in species] for rx in rxns.reactions])
        def gm(X):
            F = F0[None, :] + X @ nu
            C = feed.conc(dict(zip(species, F.T)))
            cols = []
            for rx in rxns.reactions:
                if rx.catalytic and rho is None:
                    raise ValueError
                r = rx.species_rates(C, feed.T)[rx.ref] / rx.nu[rx.ref]
                cols.append(np.broadcast_to(r * (rho if rx.catalytic else 1.0), X.shape[:1]))
            return np.stack(cols, axis=1) * V - X
        orig = cstr._multistart
        cstr._multistart = lambda g, b, F0_, nu_, s, st: _multistart(g, b, F0_, nu_, s, st, gm)
        try:
            return src(self, feed, V, n, starts)
        finally:
            cstr._multistart = orig
    cstr.CSTR._iso_states = _iso_states
