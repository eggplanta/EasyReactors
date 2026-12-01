from collections import defaultdict

N, S, E, W = 1, 2, 4, 8
GLYPHS = {N | S: "│", E | W: "─", S | E: "┌", S | W: "┐", N | E: "└", N | W: "┘", N | S | E: "├", N | S | W: "┤",
          E | W | S: "┬", E | W | N: "┴", N | S | E | W: "┼", N: "│", S: "│", E: "─", W: "─"}


class Canvas:
    def __init__(self):
        self.bits = defaultdict(int)
        self.text = {}

    def h(self, y: int, x0: int, x1: int) -> None:
        a, b = sorted((x0, x1))
        for x in range(a, b):
            self.bits[x, y] |= E
            self.bits[x + 1, y] |= W

    def v(self, x: int, y0: int, y1: int) -> None:
        a, b = sorted((y0, y1))
        for y in range(a, b):
            self.bits[x, y] |= S
            self.bits[x, y + 1] |= N

    def put(self, x: int, y: int, s: str) -> None:
        for i, c in enumerate(s):
            self.text[x + i, y] = c

    def render(self) -> str:
        cells = set(self.bits) | set(self.text)
        if not cells:
            return ""
        w = max(x for x, _ in cells) + 1
        h = max(y for _, y in cells) + 1
        rows = []
        for y in range(h):
            rows.append("".join(self.text.get((x, y)) or GLYPHS.get(self.bits.get((x, y), 0), " ")
                                for x in range(w)).rstrip())
        return "\n".join(rows)


def _back_edges(ids: list, edges: list) -> set:
    succ = defaultdict(list)
    for i, (a, b) in enumerate(edges):
        succ[a].append((i, b))
    has_in = {b for _, b in edges}
    state, back = {}, set()

    def dfs(u):
        state[u] = 1
        for i, v in succ[u]:
            if state.get(v) == 1:
                back.add(i)
            elif v not in state:
                dfs(v)
        state[u] = 2

    for r in [n for n in ids if n not in has_in] + ids:
        if r not in state:
            dfs(r)
    return back


def draw(nodes: list[tuple[str, str]], edges: list[tuple[str, str]]) -> str:
    ids = [n for n, _ in nodes]
    label = {n: f"[{t}]" for n, t in nodes}
    edges = [(a, b) for a, b in edges if a in label and b in label and a != b]
    back = _back_edges(ids, edges)
    fwd = [e for i, e in enumerate(edges) if i not in back]
    layer = {n: 0 for n in ids}
    for _ in ids:
        for a, b in fwd:
            layer[b] = max(layer[b], layer[a] + 1)

    # Dummy nodes for long forward edges
    segs, width = [], dict.fromkeys(ids, 0)
    for n in ids:
        width[n] = len(label[n])
    order_key = {n: i for i, n in enumerate(ids)}
    for k, (a, b) in enumerate(fwd):
        prev = a
        for l in range(layer[a] + 1, layer[b]):
            d = ("~", k, l)
            layer[d], width[d], order_key[d] = l, 0, order_key[a] + 0.5
            segs.append((prev, d))
            prev = d
        segs.append((prev, b))
    L = max(layer.values(), default=0) + 1
    rows = [sorted([n for n in layer if layer[n] == l], key=lambda n: order_key[n]) for l in range(L)]
    preds = defaultdict(list)
    for a, b in segs:
        preds[b].append(a)
    for _ in range(2):
        for l in range(1, L):
            pos = {n: i for i, n in enumerate(rows[l - 1])}
            bary = {n: (sum(pos[p] for p in preds[n]) / len(preds[n]) if preds[n] else i)
                    for i, n in enumerate(rows[l])}
            rows[l].sort(key=lambda n: bary[n])
    y = {n: 2 * i for r in rows for i, n in enumerate(r)}

    # Channels in each gap (gap g sits right of layer g; -1 is the left margin)
    chan = defaultdict(list)
    for a, b in segs:
        if y[a] != y[b] and a not in chan[layer[a]]:
            chan[layer[a]].append(a)
    backs = [edges[i] for i in sorted(back)]
    for k, (a, b) in enumerate(backs):
        chan[layer[a]].append(("out", k))
    gap = {g: 3 + 2 * len(chan[g]) for g in range(-1, L)}
    gap[-1] = 2 * len(chan[-1]) + (1 if chan[-1] else 0)
    x0, x = {}, gap[-1]
    for l in range(L):
        x0[l] = x
        x += max([width[n] for n in rows[l]] + [1]) + gap[l]
    gx = {g: (x0[g] + max([width[n] for n in rows[g]] + [1]) if g >= 0 else 0) for g in range(-1, L)}
    cx = {(g, key): gx[g] + 1 + 2 * j for g in chan for j, key in enumerate(chan[g])}

    c = Canvas()
    start = {n: x0[layer[n]] for n in layer}
    end = {n: start[n] + width[n] for n in layer}
    for n in layer:
        if isinstance(n, tuple):
            end[n] = start[n] + max(width[m] for m in rows[layer[n]])
            c.h(y[n], start[n] - 1, end[n])
        else:
            c.put(start[n], y[n], label[n])

    def enter(n, x_from, yy):
        c.h(yy, x_from, start[n] - 1)
        if not isinstance(n, tuple):
            c.put(start[n] - 1, yy, "►")

    for a, b in segs:
        if y[a] == y[b]:
            c.h(y[a], end[a], start[b] - 1)
            enter(b, end[a], y[b])
            continue
        xc = cx[layer[a], a]
        c.h(y[a], end[a], xc)
        c.v(xc, y[a], y[b])
        enter(b, xc, y[b])
    bottom = max(y.values(), default=0) + 2
    for k, (a, b) in enumerate(backs):
        lane = bottom + k
        xo, xi = cx[layer[a], ("out", k)], start[b] + 1 + k % max(width[b] - 2, 1)
        c.h(y[a], end[a], xo)
        c.v(xo, y[a], lane)
        c.h(lane, xo, xi)
        c.v(xi, lane, y[b] + 1)
        c.put(xi, y[b] + 1, "▲")
    return c.render()
