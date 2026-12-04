from dataclasses import dataclass, field, replace

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, HorizontalScroll, Vertical
from textual.widgets import Button, Input, Label, Select, Static

from ..core import Arrhenius, Expression, MichaelisMenten, PowerLaw, Reversible, parse_equation
from ..flowsheet import SpecError, solve
from ..flowsheet.solve import put
from . import guides
from .compute import ENERGY_MODES, ReactionSpec, Report, build_reaction
from .fsdraw import draw
from .panes import Pane
from .parsing import amounts, human_k, k_unit, mapping, orders, quantity
from .widgets import FeedEditor, ReactionRow, ReactionsEditor, box, fmt, inp, options, row, sel
from .widgets import value as _value

KINDS = ["Feed", "CSTR", "PFR", "PBR", "Mixer", "Splitter", "Heater", "Product"]
PREFIX = {"Feed": "F", "CSTR": "R", "PFR": "R", "PBR": "R", "Mixer": "M", "Splitter": "S", "Heater": "H",
          "Product": "P"}
REACTORS = ("CSTR", "PFR", "PBR")
MODES = ["Simulate", "Solve for unknowns", "Optimize"]
ROLES = {"unknown": "Unknown", "spec": "Spec", "vary": "Vary", "constraint": "Constraint"}


class FormError(ValueError):
    def __init__(self, unit: str | None, message: str):
        super().__init__(f"{unit}: {message}" if unit else message)
        self.unit = unit


# Form data

@dataclass
class UnitData:
    name: str
    kind: str
    fields: dict[str, str] = field(default_factory=dict)
    inlets: list[str] = field(default_factory=list)

    def get(self, key: str) -> str:
        return self.fields.get(key, "").strip()

    @property
    def gas(self) -> bool:
        return self.kind == "Feed" and self.get("phase") == "Gas"

    @property
    def energy(self) -> str:
        return self.get("energy") or "Isothermal" if self.kind in REACTORS else "Isothermal"

    def fractions(self) -> list[str]:
        parts = [p.strip() for p in self.get("fractions").split(",")]
        return parts + [""] * (2 - len(parts))

    def outlets(self) -> list[str]:
        if self.kind == "Product":
            return []
        if self.kind == "Splitter":
            return [str(i) for i in range(1, len(self.fractions()) + 1)]
        return ["out"]

    def n_inlets(self) -> int:
        if self.kind == "Feed":
            return 0
        return max(len(self.inlets), 2) if self.kind == "Mixer" else 1


@dataclass
class SolveRow:
    role: str
    target: str = ""
    value: str = ""
    lo: str = ""
    hi: str = ""


@dataclass
class FormData:
    reactions: list[ReactionSpec] = field(default_factory=list)
    per_mass: bool = False
    Cp: str = ""
    T_ref: str = ""
    units: list[UnitData] = field(default_factory=list)
    mode: str = "Simulate"
    rows: list[SolveRow] = field(default_factory=list)
    sense: str = "Maximize"
    objective: str = ""

    @property
    def energy(self) -> bool:
        return any(u.energy != "Isothermal" for u in self.units)


@dataclass
class Knob:
    key: str
    label: str
    path: tuple
    si: str
    unit: str
    text: str


@dataclass
class Output:
    key: str
    label: str
    expr: str
    si: str
    unit: str


def port_label(unit: str, port: str) -> str:
    return unit if port == "out" else f"{unit} · out {port}"


def outlet_options(units: list[UnitData], exclude: str | None = None) -> list[tuple[str, str]]:
    return [(port_label(u.name, p), f"{u.name}.{p}") for u in units if u.name != exclude for p in u.outlets()]


def streams(data: FormData) -> list[tuple[str, str, str]]:
    out = []
    for u in data.units:
        for i, src in enumerate(u.inlets[:u.n_inlets()]):
            if src:
                port = f"in{i + 1}" if u.kind == "Mixer" else "in"
                out.append((f"s{len(out) + 1}", src, f"{u.name}.{port}"))
    return out


def species(data: FormData) -> list[str]:
    names = []
    for r in data.reactions:
        try:
            names += list(parse_equation(r.equation)[0])
        except ValueError:
            pass
    for u in data.units:
        if u.kind == "Feed" and u.get("comp"):
            try:
                names += list(mapping(u.get("comp")))
            except ValueError:
                pass
    return list(dict.fromkeys(names))


def knobs(data: FormData) -> dict[str, Knob]:
    out = []
    for u in data.units:
        n, p = u.name, ("units", u.name)
        if u.kind == "Feed":
            out.append(Knob(f"{n}.T", f"{n} · T", p + ("T",), "K", "K", u.get("T")))
            if u.gas:
                out.append(Knob(f"{n}.P", f"{n} · P", p + ("P",), "Pa", "atm", u.get("P")))
            else:
                out.append(Knob(f"{n}.v0", f"{n} · v0", p + ("v0",), "m^3/s", "L/min", u.get("v0")))
        elif u.kind in REACTORS:
            size = ("W", "kg", "kg") if u.kind == "PBR" else ("V", "m^3", "L")
            out.append(Knob(f"{n}.{size[0]}", f"{n} · {size[0]}", p + (size[0],), size[1], size[2],
                            u.get(size[0])))
            if u.energy.startswith("Heat"):
                out.append(Knob(f"{n}.Ta", f"{n} · Ta", p + ("energy", "Ta"), "K", "K", u.get("Ta")))
        elif u.kind == "Heater":
            out.append(Knob(f"{n}.T", f"{n} · T out", p + ("T",), "K", "K", u.get("T")))
        elif u.kind == "Splitter":
            for port, text in zip(u.outlets(), u.fractions()):
                out.append(Knob(f"{n}.f{port}", f"{n} · fraction {port}", p + ("fractions", port), "dimensionless",
                                "", text))
    for i, r in enumerate(data.reactions, 1):
        if r.model not in ("Power law", "Reversible") or not r.equation.strip():
            continue
        try:
            nu = parse_equation(r.equation)[0]
            of = orders(r.orders) if r.orders.strip() else {s: -v for s, v in nu.items() if v < 0}
        except ValueError:
            continue
        n = sum(of.values())
        key = "kf" if r.model == "Reversible" or parse_equation(r.equation)[1] else "k"
        path = ("reactions", f"r{i}", "rate", key) + (("A",) if r.Ea.strip() else ())
        out.append(Knob(f"r{i}.k", f"Reaction {i} · k", path, k_unit(n, r.basis, data.per_mass),
                        human_k(n, r.basis, data.per_mass), r.k))
    return {k.key: k for k in out}


def outputs(data: FormData) -> dict[str, Output]:
    sp = species(data)
    out = [Output(f"X:{s}", f"Overall X of {s}", f"overall['X']['{s}']", "dimensionless", "") for s in sp]
    out += [Output(f"prod:{s}", f"Product flow of {s}", f"overall['products']['{s}']", "mol/s", "mol/min")
            for s in sp]
    for u in data.units:
        if u.kind in REACTORS:
            out += [Output(f"uX:{u.name}:{s}", f"{u.name} · X of {s}", f"units['{u.name}']['X']['{s}']",
                           "dimensionless", "") for s in sp]
        elif u.kind == "Heater":
            out.append(Output(f"Q:{u.name}", f"{u.name} · duty Q", f"units['{u.name}']['Q']", "W", "kW"))
    for name, src, dst in streams(data):
        where = f"{name} ({src.replace('.out', '')} → {dst.split('.')[0]})"
        out += [Output(f"C:{name}:{s}", f"C of {s} in {where}", f"streams['{name}']['C']['{s}']", "mol/m^3",
                       "mol/L") for s in sp]
        out += [Output(f"F:{name}:{s}", f"F of {s} in {where}", f"streams['{name}']['F']['{s}']", "mol/s",
                       "mol/min") for s in sp]
        out.append(Output(f"T:{name}", f"T in {where}", f"streams['{name}']['T']", "K", "K"))
    return {o.key: o for o in out}


# Spec

def _num(text: str, si: str, unit: str) -> float:
    if si == "dimensionless":
        return quantity(text, si)
    return quantity(text, si, unit or None)


def _param(p):
    if isinstance(p, Arrhenius):
        return {"A": p.A, "Ea": p.Ea, **({} if p.T_ref is None else {"T_ref": p.T_ref})}
    return float(p)


def reaction_dict(spec: ReactionSpec, per_mass: bool, energy: bool) -> dict:
    rx = build_reaction(replace(spec, catalytic=per_mass))
    r = rx.rate
    if isinstance(r, PowerLaw):
        rate = {"model": "power", "k": _param(r.k), "orders": dict(r.orders), "basis": r.basis}
    elif isinstance(r, Reversible):
        rate = {"model": "reversible", "kf": _param(r.kf), "orders_f": dict(r.orders_f),
                "orders_r": dict(r.orders_r), "K": _param(r.K), "basis": r.basis}
    elif isinstance(r, MichaelisMenten):
        rate = {"model": "michaelis", "vmax": _param(r.vmax), "Km": _param(r.Km), "substrate": r.substrate}
    elif isinstance(r, Expression):
        rate = {"model": "expression", "expr": spec.expr, "params": {k: _param(v) for k, v in r.params.items()}}
    else:
        raise ValueError(f"unsupported rate law in {spec.equation}")
    d = {"equation": rx.equation, "rate": rate, "catalytic": per_mass}
    if rx.ref:
        d["ref"] = rx.ref
    if energy:
        if not spec.dH.strip():
            raise ValueError(f"ΔHrx of {spec.equation} is required with an energy balance")
        d["dH"] = quantity(spec.dH, "J/mol", "J/mol")
    return d


def _unit_dict(u: UnitData, data: FormData, free: set) -> dict:
    def q(key, si, unit, label):
        text = u.get(key)
        if (u.name, key) in free:
            return 0.0
        if not text:
            raise FormError(u.name, f"{label} is required")
        try:
            return _num(text, si, unit)
        except ValueError as e:
            raise FormError(u.name, f"{label}: {e}") from None

    if u.kind == "Feed":
        d = {"type": "feed", "T": q("T", "K", "K", "T")}
        if not u.get("comp"):
            raise FormError(u.name, "composition is required")
        try:
            if u.gas:
                d.update(phase="gas", P=q("P", "Pa", "atm", "P"), F=amounts(u.get("comp"), "mol/s", "mol/min"))
            else:
                d.update(v0=q("v0", "m^3/s", "L/min", "v0"), C=amounts(u.get("comp"), "mol/m^3", "mol/L"))
        except FormError:
            raise
        except ValueError as e:
            raise FormError(u.name, str(e)) from None
        return d
    if u.kind in REACTORS:
        d = {"type": u.kind.lower()}
        if u.kind == "PBR":
            d["W"] = q("W", "kg", "kg", "W")
            if u.get("alpha"):
                d["alpha"] = q("alpha", "1/kg", "1/kg", "α")
        else:
            d["V"] = q("V", "m^3", "L", "V")
        if u.get("rho_b") and (u.kind == "PBR" or data.per_mass):
            d["rho_b"] = q("rho_b", "kg/m^3", "kg/m^3", "ρb")
        mode = u.energy
        if mode == "Adiabatic":
            d["energy"] = "adiabatic"
        elif mode.startswith("Heat"):
            ua = ("W/K", "W/K") if u.kind == "CSTR" else ("W/m^3/K", "W/m^3/K")
            d["energy"] = {"Ua": q("Ua", *ua, "Ua"), "Ta": q("Ta", "K", "K", "Ta")}
        return d
    if u.kind == "Splitter":
        fr = {}
        for port, text in zip(u.outlets(), u.fractions()):
            fr[port] = 0.0 if (u.name, f"f{port}") in free else (q_frac(u, text) if text else None)
        return {"type": "splitter", "fractions": fr}
    if u.kind == "Heater":
        return {"type": "heater", "T": q("T", "K", "K", "T out")}
    return {"type": u.kind.lower()}


def q_frac(u: UnitData, text: str) -> float:
    try:
        return quantity(text, "dimensionless")
    except ValueError as e:
        raise FormError(u.name, f"fraction: {e}") from None


def _var(row: SolveRow, kb: Knob) -> dict:
    kind = "unknown" if row.role == "unknown" else "vary"
    d = {kind: True}
    texts = {"guess": row.value or (kb.text if kind == "unknown" else ""), "min": row.lo, "max": row.hi}
    for k, text in texts.items():
        if text.strip():
            try:
                d[k] = _num(text, kb.si, kb.unit)
            except ValueError as e:
                raise FormError(None, f"{kb.label} {k}: {e}") from None
    return d


def active_rows(data: FormData) -> list[SolveRow]:
    roles = {"Simulate": (), "Solve for unknowns": ("unknown", "spec"), "Optimize": ("vary", "constraint")}
    return [r for r in data.rows if r.role in roles.get(data.mode, ())]


def build_spec(data: FormData) -> tuple[dict, dict[str, Knob], dict[str, Output]]:
    names = [u.name for u in data.units]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        raise FormError(None, f"duplicate unit names {sorted(dup)}")
    if not data.units:
        raise FormError(None, "add equipment with the buttons above (at least a Feed and a Product)")
    kb, outs = knobs(data), outputs(data)
    rows = active_rows(data)
    for r in rows:
        if not r.target:
            raise FormError(None, f"choose what the {ROLES[r.role].lower()} row refers to")
        if r.target not in (kb if r.role in ("unknown", "vary") else outs):
            raise FormError(None, f"{ROLES[r.role]} row refers to something that no longer exists")
    free = {(kb[r.target].path[1], kb[r.target].path[-1] if kb[r.target].path[2] != "fractions"
             else f"f{kb[r.target].path[-1]}") for r in rows if r.role in ("unknown", "vary")}
    spec = {}
    reactions = [r for r in data.reactions if r.equation.strip()]
    if reactions:
        spec["reactions"] = {}
        for i, r in enumerate(reactions, 1):
            if f"r{i}.k" in kb and (f"r{i}", kb[f"r{i}.k"].path[-1]) in free and not r.k.strip():
                r = replace(r, k=f"1 {kb[f'r{i}.k'].unit}")
            try:
                spec["reactions"][f"r{i}"] = reaction_dict(r, data.per_mass, data.energy)
            except ValueError as e:
                raise FormError(None, f"Reaction {i} ({r.equation.strip()}): {e}") from None
    if data.energy or data.Cp.strip():
        try:
            spec["thermo"] = {"Cp": amounts(data.Cp, "J/mol/K", "J/mol/K") if data.Cp.strip() else {},
                              "T_ref": quantity(data.T_ref, "K", "K") if data.T_ref.strip() else 298.15}
        except ValueError as e:
            raise FormError(None, f"Thermo: {e}") from None
    spec["units"] = {u.name: _unit_dict(u, data, free) for u in data.units}
    spec["streams"] = {n: [a, b] for n, a, b in streams(data)}
    for r in rows:
        if r.role in ("unknown", "vary"):
            k = kb[r.target]
            put(spec, k.path, _var(r, k))
    specs, cons = [], []
    for r in rows:
        if r.role not in ("spec", "constraint"):
            continue
        o = outs[r.target]
        try:
            if r.role == "spec":
                if not r.value.strip():
                    raise ValueError("target value is required")
                specs.append({"var": o.expr, "value": _num(r.value, o.si, o.unit)})
            else:
                c = {"var": o.expr}
                for k, text in (("min", r.lo), ("max", r.hi)):
                    if text.strip():
                        c[k] = _num(text, o.si, o.unit)
                cons.append(c)
        except ValueError as e:
            raise FormError(None, f"{o.label}: {e}") from None
    if specs:
        spec["specs"] = specs
    if cons:
        spec["constraints"] = cons
    if data.mode == "Optimize":
        if data.objective not in outs:
            raise FormError(None, "choose the objective to maximize or minimize")
        spec["objective"] = {data.sense.lower(): outs[data.objective].expr}
    return spec, kb, outs


# Run and report

def _factor(si: str, unit: str) -> float:
    return 1.0 if si == "dimensionless" or not unit else quantity(f"1 {unit}", si)


def sketch(data: FormData) -> str:
    nodes = [(u.name, u.name if u.kind in ("Feed", "Product") else f"{u.name} {u.kind}") for u in data.units]
    edges = [(a.split(".")[0], b.split(".")[0]) for _, a, b in streams(data)]
    return draw(nodes, edges)


def _unit_of(path: str, data: FormData) -> str | None:
    parts = path.split(".")
    if parts[0] == "units" and len(parts) > 1:
        return parts[1]
    if parts[0] == "streams" and len(parts) > 1:
        for n, _, b in streams(data):
            if n == parts[1]:
                return b.split(".")[0]
    return None


def run_flowsheet(data: FormData) -> Report:
    spec, kb, outs = build_spec(data)
    try:
        res = solve(spec)
    except SpecError as e:
        names = {".".join(map(str, k.path)): k.label for k in kb.values()}
        raise FormError(_unit_of(e.path, data), f"{names.get(e.path, e.path) or 'flowsheet'}: {e.message}") \
            from None
    return report(data, res, kb, outs)


def report(data: FormData, res: dict, kb: dict[str, Knob], outs: dict[str, Output]) -> Report:
    r = res["result"]
    rep = Report(drawing=sketch(data))
    by_path = {".".join(map(str, k.path)): k for k in kb.values()}
    rows = active_rows(data)
    status = {"simulated": "Simulated", "solved": "Solved", "optimized": "Optimized"}.get(res["status"],
                                                                                         res["status"])
    rep.summary.append(f"{status} · {res['evaluations']} flowsheet evaluation(s)")
    if data.mode == "Solve for unknowns":
        n_u = sum(x.role == "unknown" for x in rows)
        n_s = sum(x.role == "spec" for x in rows)
        rep.summary.append(f"Degrees of freedom: {n_u} unknown(s) − {n_s} spec(s) = {n_u - n_s}")
    elif data.mode == "Optimize":
        rep.summary.append(f"Optimization over {sum(x.role == 'vary' for x in rows)} variable(s)")
    if r.get("tears"):
        rep.summary.append(f"Recycle: torn at {', '.join(r['tears'])}, converged in {r['iterations']} passes")
    if "objective" in res:
        o = outs[data.objective]
        rep.summary.append(f"{data.sense} {o.label}: {fmt(res['objective']['value'] / _factor(o.si, o.unit))}"
                           f"{' ' + o.unit if o.unit else ''}")
    rep.summary += [f"⚠ {w}" for w in r.get("warnings", [])]

    def var_cell(name, v):
        k = by_path[name]
        return k.label, v["value"] / _factor(k.si, k.unit), k.unit or "-"

    if res.get("variables"):
        rep.tables.append(("Variables", ["Variable", "Value", "Unit"],
                           [list(var_cell(n, v)) for n, v in res["variables"].items()]))
    if res.get("solutions"):
        names = list(res["solutions"][0])
        heads = [f"{by_path[n].label} [{by_path[n].unit}]" if by_path[n].unit else by_path[n].label
                 for n in names]
        rep.tables.append((f"All {len(res['solutions'])} solutions (first one shown below)", ["#"] + heads,
                           [[i] + [var_cell(n, s[n])[1] for n in names] for i, s in
                            enumerate(res["solutions"], 1)]))
    by_expr = {o.expr: o for o in outs.values()}
    if res.get("specs"):
        rep.tables.append(("Specs", ["Spec", "Target", "Value", "Unit"],
                           [[by_expr[s["var"]].label, s["target"] / _factor(by_expr[s["var"]].si,
                                                                            by_expr[s["var"]].unit),
                             s["value"] / _factor(by_expr[s["var"]].si, by_expr[s["var"]].unit),
                             by_expr[s["var"]].unit or "-"] for s in res["specs"]]))
    if res.get("constraints"):
        rows_c = []
        for c in res["constraints"]:
            o = by_expr[c["var"]]
            f = _factor(o.si, o.unit)
            rows_c.append([o.label, None if c["min"] is None else c["min"] / f,
                           None if c["max"] is None else c["max"] / f, c["value"] / f, o.unit or "-"])
        rep.tables.append(("Constraints", ["Constraint", "Min", "Max", "Value", "Unit"], rows_c))

    sp = list(dict.fromkeys(s for st in r["streams"].values() for s in st["F"]))
    gas = any(st["phase"] == "gas" for st in r["streams"].values())
    srows, crows = [], []
    for name, st in r["streams"].items():
        where = f"{st['from'].replace('.out', '')} → {st['to'].split('.')[0]}"
        srows.append([name, where, st["T"], st["v"] * 60000] + ([st["P"] / 101325] if gas else [])
                     + [st["F"].get(s, 0.0) * 60 for s in sp])
        crows.append([name] + [st["C"].get(s, 0.0) / 1000 for s in sp])
    rep.tables.append(("Streams", ["Stream", "From → To", "T [K]", "v [L/min]"] + (["P [atm]"] if gas else [])
                       + [f"F {s} [mol/min]" for s in sp], srows))
    rep.tables.append(("Concentrations [mol/L]", ["Stream"] + sp, crows))

    urows = []
    for u in data.units:
        d = r["units"].get(u.name, {})
        size, note = "-", ""
        if u.kind in REACTORS:
            size = f"{fmt(d['W'])} kg" if "W" in d else f"{fmt(d['V'] * 1000)} L" if "V" in d else "-"
            ss = d.get("steady_states") or []
            if len(ss) > 1:
                note = f"{len(ss)} steady states, #{d['selected'] + 1} used"
            if d.get("empty"):
                note = "no flow"
        elif u.kind == "Heater" and "Q" in d:
            note = f"Q = {fmt(d['Q'] / 1000)} kW"
        elif u.kind == "Splitter":
            note = ", ".join(f"{p}: {fmt(v)}" for p, v in d.get("fractions", {}).items())
        X = ", ".join(f"{s} {fmt(x)}" for s, x in d.get("X", {}).items())
        tau = d["tau"] / 60 if "tau" in d else None
        urows.append([u.name, u.kind, size, tau, X or "-", note or "-"])
    rep.tables.append(("Equipment", ["Unit", "Type", "Size", "τ [min]", "X", "Note"], urows))
    X = r["overall"]["X"]
    if X:
        rep.tables.append(("Overall", ["Species", "Fed [mol/min]", "Products [mol/min]", "X"],
                           [[s, r["overall"]["fed"].get(s, 0.0) * 60, r["overall"]["products"].get(s, 0.0) * 60,
                             X.get(s)] for s in sp]))
    return rep


# Examples

def _eo():
    return [ReactionSpec("EO + W > EG", ref="EO", orders="EO=1", k="0.311 1/min")]


def _eo_feed(name="F1"):
    return UnitData(name, "Feed", {"phase": "Liquid", "T": "300", "v0": "7.24 L/s", "comp": "EO=8.05, W=27.8"})


EXAMPLES = {
    "Fogler 5-2(c): two CSTRs in series": FormData(
        _eo(), units=[_eo_feed(), UnitData("R1", "CSTR", {"V": "800 gallon"}, ["F1.out"]),
                      UnitData("R2", "CSTR", {"V": "800 gallon"}, ["R1.out"]),
                      UnitData("P1", "Product", inlets=["R2.out"])]),
    "Fogler 5-2(a): CSTR volume for X = 0.8": FormData(
        _eo(), units=[_eo_feed(), UnitData("R1", "CSTR", {}, ["F1.out"]),
                      UnitData("P1", "Product", inlets=["R1.out"])],
        mode="Solve for unknowns", rows=[SolveRow("unknown", "R1.V", "1000"), SolveRow("spec", "X:EO", "0.8")]),
    "PFR with recycle (R = 2): V for X = 0.8": FormData(
        [ReactionSpec("A > B", k="0.1 1/s")],
        units=[UnitData("F1", "Feed", {"phase": "Liquid", "T": "300", "v0": "60", "comp": "A=1"}),
               UnitData("M1", "Mixer", inlets=["F1.out", "S1.1"]),
               UnitData("R1", "PFR", {}, ["M1.out"]),
               UnitData("S1", "Splitter", {"fractions": "2/3, "}, ["R1.out"]),
               UnitData("P1", "Product", inlets=["S1.2"])],
        mode="Solve for unknowns",
        rows=[SolveRow("unknown", "R1.V", lo="1", hi="1000"), SolveRow("spec", "X:A", "0.8")]),
    "Fogler 8-3: PFR size for the most B": FormData(
        [ReactionSpec("A > B", k="0.5 1/h"), ReactionSpec("B > C", k="0.2 1/h")],
        units=[UnitData("F1", "Feed", {"phase": "Liquid", "T": "300", "v0": "1 L/h", "comp": "A=2"}),
               UnitData("R1", "PFR", {}, ["F1.out"]), UnitData("P1", "Product", inlets=["R1.out"])],
        mode="Optimize", rows=[SolveRow("vary", "R1.V", lo="0.01", hi="100")], objective="C:s2:B"),
}


# Widgets

def value(root, selector: str) -> str:
    w = root.query_one(selector)
    return "" if isinstance(w, Select) and w.is_blank() else _value(root, selector)


def set_options(s: Select, choices: list[tuple[str, str]]) -> None:
    keep = s.value
    with s.prevent(Select.Changed):
        s.set_options(choices)
        if keep in {v for _, v in choices}:
            s.value = keep

ABOUT = {"Feed": "liquid or gas feed", "CSTR": "stirred tank", "PFR": "plug flow tube",
         "PBR": "packed bed, rates per kg of catalyst", "Mixer": "mixes all inlets",
         "Splitter": "splits one stream by fractions", "Heater": "sets the outlet temperature",
         "Product": "process outlet"}
FREE_HINT = {"unknown": "? unknown (see Problem)", "vary": "? varied (see Problem)"}

UNIT_FIELDS = {
    "CSTR": [("V", "V [L]", "e.g. 800 gallon · 2 m3")],
    "PFR": [("V", "V [L]", "e.g. 500 · 2 m3")],
    "PBR": [("W", "W [kg]", "catalyst mass"), ("alpha", "α [1/kg]", "pressure drop, blank = none")],
    "Splitter": [("fractions", "Fractions", "e.g. 0.3, 0.7 · leave the last blank for the rest")],
    "Heater": [("T", "T out [K]", "e.g. 350 · 80 degC")],
}


class UnitBox(Vertical):
    def __init__(self, data: UnitData, choices: list[tuple[str, str]]):
        super().__init__(classes="box unit")
        self.unit = data
        self.choices = choices
        self.per_mass = False
        self.border_title = f"{data.name} · {data.kind}"

    def compose(self) -> ComposeResult:
        u = self.unit
        yield Horizontal(Static(Text(ABOUT[u.kind]), classes="about"),
                         Button("✕", variant="error", classes="u-remove", compact=True), classes="uhead")
        with Vertical(classes="inlets"):
            for i in range(u.n_inlets()):
                yield self._inlet(i)
        if u.kind == "Mixer":
            yield Button("+ Inlet", classes="small u-addin", compact=True)
        if u.kind == "Feed":
            yield FeedEditor()
        for key, label, hint in UNIT_FIELDS.get(u.kind, []):
            yield row(label, inp(u.get(key), placeholder=hint, id=key))
        if u.kind in REACTORS:
            yield row("ρb [kg/m3]", inp(u.get("rho_b"), placeholder="bulk density (catalytic rates)", id="rho_b"),
                      "u-rho_b")
            yield row("Energy", sel(options(ENERGY_MODES), value=u.energy, allow_blank=False, id="energy"))
            ua = "UA [W/K]" if u.kind == "CSTR" else "Ua [W/m3/K]"
            yield row(ua, inp(u.get("Ua"), placeholder="heat transfer coefficient × area", id="Ua"), "u-Ua")
            yield row("Ta [K]", inp(u.get("Ta"), placeholder="coolant temperature", id="Ta"), "u-Ta")

    def _inlet(self, i: int) -> Horizontal:
        u = self.unit
        label = f"Inlet {i + 1}" if u.kind == "Mixer" else "Inlet"
        src = u.inlets[i] if i < len(u.inlets) else ""
        valid = {v for _, v in self.choices}
        return row(label, sel(self.choices, prompt="not connected", value=src if src in valid else Select.NULL,
                              classes="inlet"))

    def on_mount(self) -> None:
        if self.unit.kind == "Feed":
            fe = self.query_one(FeedEditor)
            fe.set(**{k: v for k, v in self.unit.fields.items() if k in ("phase", "T", "P", "v0", "comp")})
        self.refresh_fields()

    def refresh_fields(self, per_mass: bool | None = None) -> None:
        if per_mass is not None:
            self.per_mass = per_mass
        if self.unit.kind not in REACTORS:
            return
        heat = value(self, "#energy").startswith("Heat")
        self.query_one("#u-Ua").display = heat
        self.query_one("#u-Ta").display = heat
        self.query_one("#u-rho_b").display = self.unit.kind == "PBR" or self.per_mass

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id == "energy":
            self.refresh_fields()

    def mark_free(self, free: dict[str, str]) -> None:
        for w in self.query(Input):
            if w.id not in ("T", "P", "v0", "V", "W", "Ta"):
                continue
            if not hasattr(w, "hint0"):
                w.hint0 = w.placeholder
            role = free.get(w.id)
            w.placeholder = FREE_HINT[role] if role else w.hint0
            w.set_class(bool(role), "free")

    async def add_inlet(self) -> None:
        await self.query_one(".inlets").mount(self._inlet(len(self.query(".inlet"))))

    def data(self) -> UnitData:
        u = self.unit
        fields = {}
        if u.kind == "Feed":
            fields = {k: value(self, f"#{k}") for k in ("phase", "T", "P", "v0", "comp")}
        for key, _, _ in UNIT_FIELDS.get(u.kind, []):
            fields[key] = value(self, f"#{key}")
        if u.kind in REACTORS:
            fields.update({k: value(self, f"#{k}") for k in ("rho_b", "energy", "Ua", "Ta")})
        inlets = ["" if s.is_blank() else str(s.value) for s in self.query(".inlet").results(Select)]
        return UnitData(u.name, u.kind, fields, inlets)

    def set_choices(self, choices: list[tuple[str, str]]) -> None:
        if choices == self.choices:
            return
        self.choices = choices
        for s in self.query(".inlet").results(Select):
            set_options(s, choices)


class SolveRowBox(Vertical):
    FIELDS = {"unknown": ("guess", "min", "max"), "spec": ("=",), "vary": ("min", "max"),
              "constraint": ("min", "max")}
    HINTS = {"guess": "optional", "min": "optional", "max": "optional", "=": "target value"}

    def __init__(self, data: SolveRow, choices: list[tuple[str, str]], units: dict[str, str]):
        super().__init__(classes="srow")
        self.row = data
        self.choices = choices
        self.units = units

    def compose(self) -> ComposeResult:
        r = self.row
        valid = {v for _, v in self.choices}
        hints = dict(self.HINTS, min="required", max="required") if r.role == "vary" else self.HINTS
        yield Horizontal(Label(Text(ROLES[r.role]), classes="lbl"),
                         sel(self.choices, prompt="choose…", value=r.target if r.target in valid else Select.NULL,
                             classes="target"),
                         Button("✕", variant="error", classes="s-remove", compact=True), classes="row")
        vals = {"guess": r.value, "=": r.value, "min": r.lo, "max": r.hi}
        fields = []
        for f in self.FIELDS[r.role]:
            fields += [Label(Text(f), classes="sname"),
                       inp(vals[f], placeholder=hints[f], classes=f"sval s-{'value' if f in ('guess', '=') else f}")]
        yield Horizontal(Label("", classes="lbl"), *fields, Label("", classes="sunit"), classes="row")

    def on_mount(self) -> None:
        self.update_hints()

    def update_hints(self) -> None:
        unit = self.units.get(value(self, ".target"), "")
        self.query_one(".sunit", Label).update(Text(f"[{unit}]" if unit else ""))

    def on_select_changed(self, event: Select.Changed) -> None:
        if "target" in event.select.classes:
            self.update_hints()

    def data(self) -> SolveRow:
        get = lambda c: value(self, c) if self.query(c) else ""
        return SolveRow(self.row.role, value(self, ".target"), get(".s-value"), get(".s-min"), get(".s-max"))

    def set_choices(self, choices, units) -> None:
        self.units = units
        if choices != self.choices:
            self.choices = choices
            set_options(self.query_one(".target", Select), choices)
        self.update_hints()


class FlowsheetPane(Pane):
    GUIDE = guides.FLOWSHEET

    def form(self):
        yield box("Flowsheet",
                  row("Example", sel(options(list(EXAMPLES)), prompt="load an example…", id="ex")),
                  *[Horizontal(*[Button(f"+ {k}", name=k, classes="small add-unit", compact=True) for k in group],
                               classes="palette") for group in (KINDS[:1] + KINDS[4:], KINDS[1:4])],
                  HorizontalScroll(Static("", id="fsketch", classes="drawing sketch"), id="sk-wrap"))
        yield Vertical(id="units")
        yield box("Reactions",
                  row("Rates per", sel([("Volume  (−r, mol/L/min)", "volume"),
                                        ("Catalyst mass  (−r', mol/kg/min)", "mass")],
                                       value="volume", allow_blank=False, id="rbasis")),
                  ReactionsEditor())
        yield box("Thermo", row("Cp [J/mol/K]", inp(placeholder="every species, inerts too: A=141, B=141",
                                                    id="th-Cp")),
                  row("T of ΔH [K]", inp(placeholder="reference T of ΔHrx (blank = 298.15)", id="th-Tref")),
                  id="thermo")
        yield box("Problem",
                  row("Mode", sel(options(MODES), value="Simulate", allow_blank=False, id="mode")),
                  Vertical(id="srows"),
                  Horizontal(Button("+ Unknown", name="unknown", classes="small add-row", compact=True),
                             Button("+ Spec", name="spec", classes="small add-row", compact=True),
                             id="solve-add", classes="palette"),
                  Horizontal(Button("+ Variable", name="vary", classes="small add-row", compact=True),
                             Button("+ Constraint", name="constraint", classes="small add-row", compact=True),
                             id="opt-add", classes="palette"),
                  row("Objective", Horizontal(sel(options(["Maximize", "Minimize"]), value="Maximize",
                                                  allow_blank=False, id="sense"),
                                              sel([], prompt="choose…", id="objective"), classes="multi"),
                      "p-objective"),
                  id="problem")

    _obj_choices: list = []
    _loading = False

    def on_mount(self) -> None:
        self.refresh_all()

    # Form state

    def boxes(self) -> list[UnitBox]:
        return list(self.query(UnitBox))

    def data(self) -> FormData:
        th = lambda k: value(self, f"#{k}")
        rows = [r.data() for r in self.query(SolveRowBox)]
        objective = value(self, "#objective")
        specs = [s for s in self.query_one(ReactionsEditor).specs() if s.equation.strip()]
        return FormData(specs, value(self, "#rbasis") == "mass", th("th-Cp"), th("th-Tref"), [b.data() for b in self.boxes()], value(self, "#mode"), rows,
                        value(self, "#sense"), objective)

    def refresh_all(self) -> None:
        if not self.is_mounted or self._loading:
            return
        data = self.data()
        for b in self.boxes():
            b.set_choices(outlet_options(data.units, b.unit.name))
            b.refresh_fields(data.per_mass)
        kb, outs = knobs(data), outputs(data)
        k_choices = [(k.label, k.key) for k in kb.values()]
        o_choices = [(o.label, o.key) for o in outs.values()]
        units = {**{k.key: k.unit for k in kb.values()}, **{o.key: o.unit for o in outs.values()}}
        for r in self.query(SolveRowBox):
            r.set_choices(k_choices if r.row.role in ("unknown", "vary") else o_choices, units)
        if o_choices != self._obj_choices:
            self._obj_choices = o_choices
            set_options(self.query_one("#objective", Select), o_choices)
        mode = data.mode
        roles = {"Solve for unknowns": ("unknown", "spec"), "Optimize": ("vary", "constraint")}.get(mode, ())
        for r in self.query(SolveRowBox):
            r.display = r.row.role in roles
        self.query_one("#solve-add").display = mode == "Solve for unknowns"
        self.query_one("#opt-add").display = mode == "Optimize"
        self.query_one("#p-objective").display = mode == "Optimize"
        self.query_one("#thermo").display = data.energy
        self.query_one(ReactionsEditor).set_energy(data.energy)
        self.query_one(ReactionsEditor).set_per_mass(data.per_mass)
        self.mark_free(data, kb)
        self.query_one("#sk-wrap").display = bool(data.units)
        self.query_one("#fsketch", Static).update(Text(sketch(data)))

    def mark_free(self, data: FormData, kb: dict[str, Knob]) -> None:
        free: dict[str, dict[str, str]] = {}
        for r in active_rows(data):
            if r.role in ("unknown", "vary") and r.target in kb:
                path = kb[r.target].path
                free.setdefault(path[1], {})[path[-1] if path[0] == "units" else "k"] = r.role
        for b in self.boxes():
            b.mark_free(free.get(b.unit.name, {}))
        rows = [x for x in self.query(ReactionRow) if x.spec().equation.strip()]
        for i, x in enumerate(rows, 1):
            w = x.query_one("#k", Input)
            if not hasattr(w, "hint0"):
                w.hint0 = w.placeholder
            role = free.get(f"r{i}", {}).get("k")
            w.placeholder = FREE_HINT[role] if role else w.hint0
            w.set_class(bool(role), "free")

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id in ("eq", "orders", "comp", "fractions", "Ea", "k"):
            self.refresh_all()

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id == "ex":
            if not event.select.is_blank():
                self.run_worker(self.load(EXAMPLES[event.value]), exclusive=True, group="load")
            return
        if event.select.id in ("mode", "rbasis", "energy", "phase", "model") or "inlet" in event.select.classes:
            self.refresh_all()

    def new_name(self, kind: str) -> str:
        used = {b.unit.name for b in self.boxes()}
        i = 1
        while f"{PREFIX[kind]}{i}" in used:
            i += 1
        return f"{PREFIX[kind]}{i}"

    async def add_unit(self, kind: str) -> None:
        data = self.data()
        u = UnitData(self.new_name(kind), kind)
        if kind == "Feed":
            u.fields = {"phase": "Liquid", "T": "300"}
        used = {s for x in data.units for s in x.inlets}
        free = [f"{x.name}.{p}" for x in data.units for p in x.outlets() if f"{x.name}.{p}" not in used]
        if u.n_inlets() and free:
            u.inlets = [free[-1]]
        all_units = data.units + [u]
        new = UnitBox(u, outlet_options(all_units, u.name))
        await self.query_one("#units").mount(new)
        self.refresh_all()
        self.call_after_refresh(new.scroll_visible, animate=False)

    async def add_row(self, role: str) -> None:
        data = self.data()
        if role in ("unknown", "vary"):
            choices = [(k.label, k.key) for k in knobs(data).values()]
        else:
            choices = [(o.label, o.key) for o in outputs(data).values()]
        await self.query_one("#srows").mount(SolveRowBox(SolveRow(role), choices, {}))
        self.refresh_all()

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        b = event.button
        if "add-unit" in b.classes:
            await self.add_unit(b.name)
        elif "add-row" in b.classes:
            await self.add_row(b.name)
        elif "u-remove" in b.classes:
            await b.query_ancestor(UnitBox).remove()
            self.refresh_all()
        elif "u-addin" in b.classes:
            await b.query_ancestor(UnitBox).add_inlet()
            self.refresh_all()
        elif "s-remove" in b.classes:
            await b.query_ancestor(SolveRowBox).remove()
        else:
            await super().on_button_pressed(event)

    async def load(self, data: FormData) -> None:
        self._loading = True
        try:
            await self._load(data)
        finally:
            self._loading = False
        self.refresh_all()

    async def _load(self, data: FormData) -> None:
        self.query_one("#rbasis", Select).value = "mass" if data.per_mass else "volume"
        await self.query_one(ReactionsEditor).load(data.reactions or [ReactionSpec("")])
        self.query_one("#th-Cp", Input).value = data.Cp
        self.query_one("#th-Tref", Input).value = data.T_ref
        units = self.query_one("#units")
        await units.remove_children()
        await units.mount_all([UnitBox(u, outlet_options(data.units, u.name)) for u in data.units])
        self.query_one("#mode", Select).value = data.mode
        self.query_one("#sense", Select).value = data.sense
        kb, outs = knobs(data), outputs(data)
        k_choices = [(k.label, k.key) for k in kb.values()]
        o_choices = [(o.label, o.key) for o in outs.values()]
        srows = self.query_one("#srows")
        await srows.remove_children()
        await srows.mount_all([SolveRowBox(r, k_choices if r.role in ("unknown", "vary") else o_choices, {})
                               for r in data.rows])
        obj = self.query_one("#objective", Select)
        self._obj_choices = o_choices
        with obj.prevent(Select.Changed):
            obj.set_options(o_choices)
            if data.objective in outs:
                obj.value = data.objective

    async def example(self) -> None:
        name = value(self, "#ex") or next(iter(EXAMPLES))
        await self.load(EXAMPLES[name])

    # Run

    def mark(self, unit: str | None) -> None:
        for b in self.boxes():
            b.set_class(b.unit.name == unit, "error")

    def job(self):
        self.mark(None)
        data = self.data()

        def run():
            try:
                return run_flowsheet(data)
            except FormError as e:
                self.app.call_from_thread(self.mark, e.unit)
                raise
        return run
