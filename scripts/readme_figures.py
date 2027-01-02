#!/usr/bin/env python3
"""Writes the README figures to docs/img as animated SVG.

Usage: readme_figures.py

The timing figures read the logs of scripts/bench.py: target/bench-ex2.log, target/bench-ex19.log,
target/bench-gpu-ex2.log, and target/bench-ex5adj.log. The highlights figure draws the ranges in
HIGHLIGHTS, and the other figures are drawings. The Gray-Scott picture renders the file that\n`ts-grayscott -forwardonly -da_grid_x 128 -da_grid_y 128 -ts_max_time 2000 -ts_time_step 1\n-save_field target/grayscott.txt` writes. Animations
stop under prefers-reduced-motion and leave the final picture.
"""

import math
import os
import re
from xml.sax.saxutils import escape

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs/img")

TEXT, MUTED, LINE, CARD, INK = "#e6edf3", "#9aa6c4", "#2a3566", "#111832", "#0b1020"
ORANGE, PINK, VIOLET, TEAL = "#ff7a3d", "#f472b6", "#a78bfa", "#2dd4bf"
AMBER, BLUE, GREEN = "#fbbf24", "#60a5fa", "#4ade80"
SANS = 'ui-sans-serif, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif'
MONO = 'ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace'


def svg(width, height, body, css=""):
    """Wraps body in an SVG with the shared background, fonts, and reduced-motion rule."""
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" \
viewBox="0 0 {width} {height}" role="img">
<defs>
<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
<stop offset="0" stop-color="#0b1020"/><stop offset="1" stop-color="#1b1440"/></linearGradient>
<linearGradient id="brand" x1="0" y1="0" x2="1" y2="0">
<stop offset="0" stop-color="{ORANGE}"/><stop offset=".5" stop-color="{PINK}"/>
<stop offset="1" stop-color="{VIOLET}"/></linearGradient>
</defs>
<style>
text {{ font-family: {SANS}; fill: {TEXT}; }}
.mono {{ font-family: {MONO}; white-space: pre; }}
.muted {{ fill: {MUTED}; }}
.title {{ font-size: 22px; font-weight: 700; }}
.sub {{ font-size: 14px; fill: {MUTED}; }}
{css}
@media (prefers-reduced-motion: reduce) {{ * {{ animation: none !important; }} }}
</style>
<rect width="{width}" height="{height}" rx="18" fill="url(#bg)"/>
{body}
</svg>
"""


def write(name, content):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        f.write(content)
    print(f"wrote docs/img/{name}")


def chip(x, y, label, color, size=13, mono=False, filled=False):
    """A rounded label; returns its SVG and width."""
    w = len(label) * size * (0.6 if mono else 0.56) + 2 * size
    h = size * 2
    fill = color if filled else "none"
    tc = INK if filled else color
    cls = ' class="mono"' if mono else ""
    return (f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{h}" rx="{h / 2}" fill="{fill}" '
            f'stroke="{color}" stroke-width="1.5"/>'
            f'<text{cls} x="{x + w / 2:.1f}" y="{y + h * 0.68:.1f}" font-size="{size}" '
            f'text-anchor="middle" style="fill:{tc}" font-weight="600">{escape(label)}</text>', w)


def lerp_color(stops, t):
    t = min(max(t, 0.0), 1.0) * (len(stops) - 1)
    i = min(int(t), len(stops) - 2)
    a, b = stops[i], stops[i + 1]
    f = t - i
    ca = [int(a[k:k + 2], 16) for k in (1, 3, 5)]
    cb = [int(b[k:k + 2], 16) for k in (1, 3, 5)]
    return "#" + "".join(f"{round(p + (q - p) * f):02x}" for p, q in zip(ca, cb))


def hero():
    """The banner: the name, the pitch, and a field swept by a wave like a solver at work."""
    stops = ["#1e1b4b", "#4c1d95", "#a21caf", "#f472b6", "#ff7a3d", "#fbbf24"]
    cols, rows, pitch, x0, y0 = 25, 14, 16, 528, 38
    cells = []
    for j in range(rows):
        for i in range(cols):
            x, y = i / (cols - 1), j / (rows - 1)
            # A vortex under a moving lid, roughly the driven cavity of ex19.
            v = 0.5 * x + 0.6 * math.sin(math.pi * x) * math.sin(math.pi * (1 - y) ** 1.4) \
                + 0.15 * math.cos(3 * x + 2 * y)
            color = lerp_color(stops, v * 0.85)
            cells.append(f'<rect class="c" x="{x0 + i * pitch}" y="{y0 + j * pitch}" width="13" '
                         f'height="13" rx="3" fill="{color}" '
                         f'style="animation-delay:{(i + 1.6 * j) * 0.045 - 4.5:.3f}s"/>')
    css = """
.c { opacity: .92; animation: wave 4.5s ease-in-out infinite; }
@keyframes wave { 0%, 100% { opacity: .3; } 18% { opacity: 1; } 45% { opacity: .62; } }
"""
    parts = []
    x = 40
    for label, color in [("f32 · f64 · complex", TEAL), ("exact AD Jacobians", VIOLET),
                         ("CUDA backend", GREEN)]:
        s, w = chip(x, 222, label, color)
        parts.append(s)
        x += w + 10
    body = f"""
<text x="38" y="112" font-size="76" font-weight="800" letter-spacing="-2" \
style="fill:url(#brand)">oxpetsc</text>
<text x="40" y="154" font-size="21" font-weight="600">PETSc's solvers, redesigned in Rust</text>
<text x="40" y="184" font-size="15" class="muted">Tested against C PETSc configuration by \
configuration,</text>
<text x="40" y="204" font-size="15" class="muted">and often several times faster, on CPUs and GPUs.</text>
{''.join(parts)}
{''.join(cells)}
"""
    write("hero.svg", svg(960, 300, body, css))


def appear(name, start, end=93.0):
    """Keyframes that show an element from start percent until end percent of the loop."""
    return (f"@keyframes {name} {{ 0%, {start:.1f}% {{ opacity: 0; }} "
            f"{start + 2:.1f}%, {end:.1f}% {{ opacity: 1; }} 97%, 100% {{ opacity: 0; }} }}\n")


def stack():
    """The command line picks the solver, preconditioner, device, and process count."""
    loop = 12.0
    times = [1.0, 2.6, 4.2, 5.8, 7.4]  # the processes, KSP, PC, device, and the output
    pct = [100 * t / loop for t in times]
    css = "".join(appear(f"a{k}", p) for k, p in enumerate(pct))
    css += "".join(f".a{k} {{ animation: a{k} {loop}s linear infinite; }}\n" for k in range(5))
    char = 9.6
    tokens = [("mpiexec -n 4 ./ex2", ORANGE), ("-ksp_type cg", BLUE), ("-pc_type jacobi", VIOLET),
              ("-device cuda", TEAL)]
    xs, x = [], 84
    for t, _ in tokens:
        xs.append(x)
        x += (len(t) + 1) * char
    cursor = [84] + [xs[k] + (len(tokens[k][0]) + 1) * char for k in range(4)]
    keys = []
    for k, cx in enumerate(cursor):
        lo = 0 if k == 0 else pct[k - 1]
        hi = pct[k] if k < 4 else 93
        keys.append(f"{lo:.1f}%, {hi:.1f}% {{ transform: translateX({cx - cursor[4]:.1f}px); }}")
    css += ("@keyframes move { " + " ".join(keys) +
            f" 100% {{ transform: translateX({84 - cursor[4]:.1f}px); }} }}\n"
            f".move {{ animation: move {loop}s steps(1, end) infinite; }}\n"
            "@keyframes blink { 0%, 49% { opacity: 1; } 50%, 100% { opacity: 0; } }\n"
            ".blink { animation: blink 1s steps(1, end) infinite; }\n")
    term = [f'<text class="mono" x="60" y="122" font-size="16" style="fill:{GREEN}">$</text>']
    for k, ((t, color), tx) in enumerate(zip(tokens, xs)):
        term.append(f'<text class="mono a{k}" x="{tx:.1f}" y="122" font-size="16" '
                    f'style="fill:{color}">{escape(t)}</text>')
    term.append(f'<g class="move"><rect class="blink" x="{cursor[4]:.1f}" y="107" width="9" '
                f'height="19" '
                f'fill="{TEXT}"/></g>')
    # The output of the command above on 4 processes sharing one GPU.
    out = "Norm of error 1.6744e-05 iterations 13"
    term.append(f'<text class="mono a4" x="60" y="152" font-size="14" style="fill:{MUTED}">'
                f'{escape(out)}</text>')

    rows = [
        ("Krylov method", "KSP", BLUE, ["gmres", "fgmres", "cg"], 2, 1),
        ("Preconditioner", "PC", VIOLET, ["none", "jacobi", "ilu", "bjacobi"], 1, 2),
        ("Memory", "Device", TEAL, ["host", "cuda"], 1, 3),
        ("Processes", "Comm", ORANGE, ["rank 0", "rank 1", "rank 2", "rank 3"], None, 0),
    ]
    layers = []
    for r, (name, short, color, choices, pick, step) in enumerate(rows):
        y = 192 + r * 54
        layers.append(f'<rect x="40" y="{y}" width="880" height="44" rx="10" fill="{CARD}" '
                      f'stroke="{LINE}"/>')
        layers.append(f'<text x="58" y="{y + 28}" font-size="16" font-weight="700" '
                      f'style="fill:{color}">{name}</text>')
        layers.append(f'<text class="mono muted" x="200" y="{y + 28}" font-size="13">{short}'
                      f'</text>')
        x = 280
        for c, label in enumerate(choices):
            off, w = chip(x, y + 9, label, LINE, size=13, mono=True)
            off = off.replace(f'style="fill:{LINE}"', f'style="fill:{MUTED}"')
            layers.append(off)
            if pick is None or c == pick:
                on, _ = chip(x, y + 9, label, color, size=13, mono=True, filled=True)
                layers.append(f'<g class="a{step}">{on}</g>')
            x += w + 12
    body = f"""
<text class="title" x="40" y="44">Compose the solver at run time</text>
<text class="sub" x="40" y="68">Options choose every layer, as in PETSc. The same binary runs on \
the CPU or the GPU.</text>
<rect x="40" y="88" width="880" height="84" rx="10" fill="#070b17" stroke="{LINE}"/>
{''.join(term)}
{''.join(layers)}
"""
    write("stack.svg", svg(960, 420, body, css))


CODE = [
    [("impl ", PINK), ("PointFunction", TEAL), ("<4> ", TEXT), ("for ", PINK), ("Cavity", TEAL),
     (" {", TEXT)],
    [("    fn ", PINK), ("eval", BLUE), ("<", TEXT), ("T", AMBER), (": ", TEXT), ("Scalar", TEAL),
     (">(&self, x: &", TEXT), ("Patch", TEAL), ("<", TEXT), ("T", AMBER), (", 4>)", TEXT)],
    [("        -> [", TEXT), ("T", AMBER), ("; 4] {", TEXT)],
    [("        let ", PINK), ("q = x[(0, 0)];", TEXT)],
    [("        let ", PINK), ("(w, e) = (x[(-1, 0)], x[(1, 0)]);", TEXT)],
    [("        let ", PINK), ("(s, n) = (x[(0, -1)], x[(0, 1)]);", TEXT)],
    [("        // upwinding, Laplacians, buoyancy", MUTED)],
    [("        let ", PINK), ("fu = lap(U) - half * (n[OMEGA] - s[OMEGA]) * hx;", TEXT)],
    [("        // ...", MUTED)],
    [("        [fu, fv, fomega, ftemp]", TEXT)],
    [("    }", TEXT)],
    [("}", TEXT)],
]


def ad():
    """One residual runs on f64 and on dual numbers, giving F(x), J, and J v."""
    loop = 9.0
    lines = []
    for k, spans in enumerate(CODE):
        t = "".join(f'<tspan style="fill:{c}">{escape(s)}</tspan>' for s, c in spans)
        lines.append(f'<text class="mono" xml:space="preserve" x="62" y="{150 + k * 20}" '
                     f'font-size="12.5">{t}</text>')
    outputs = [
        ("Residual F(x)", "T = f64, f32, or complex", "every Newton step", TEAL, "f64"),
        ("Exact Jacobian J", "T = Dual, one evaluation per grid point", "-snes_jacobian ad", VIOLET,
         "Dual<f64, N>"),
        ("Exact product J·v", "T = Dual seeded with v, matrix-free", "-snes_jacobian ad_product", AMBER,
         "Dual<f64, 1>"),
    ]
    css = ""
    parts = []
    for k, (title, line, opt, color, ty) in enumerate(outputs):
        y = 96 + k * 104
        lo, hi = 100 * k / 3, 100 * (k + 1) / 3
        css += (f"@keyframes on{k} {{ 0%, {max(lo - 0.1, 0):.1f}% {{ opacity: 0; }} "
                f"{lo + 1:.1f}%, {hi - 1:.1f}% {{ opacity: 1; }} "
                f"{hi:.1f}%, 100% {{ opacity: 0; }} }}\n"
                f".on{k} {{ animation: on{k} {loop}s linear infinite; }}\n")
        parts.append(f'<rect x="600" y="{y}" width="320" height="88" rx="12" fill="{CARD}" '
                     f'stroke="{LINE}"/>')
        parts.append(f'<rect class="on{k}" x="600" y="{y}" width="320" height="88" rx="12" '
                     f'fill="none" stroke="{color}" stroke-width="2.5"/>')
        parts.append(f'<text x="620" y="{y + 30}" font-size="17" font-weight="700" '
                     f'style="fill:{color}">{escape(title)}</text>')
        parts.append(f'<text x="620" y="{y + 54}" font-size="13" class="muted">{escape(line)}'
                     f'</text>')
        parts.append(f'<text class="mono" x="620" y="{y + 75}" font-size="12.5" '
                     f'style="fill:{TEXT}">{escape(opt)}</text>')
        # The badge over the code shows the type of the current phase.
        cls = f"on{k}"
        bw = (len(ty) + 4) * 7.8 + 24
        parts.append(f'<g class="{cls}" style="opacity:{1 if k == 0 else 0}">'
                     f'<rect x="{516 - bw:.1f}" y="104" width="{bw:.1f}" height="26" rx="13" '
                     f'fill="{color}"/>'
                     f'<text class="mono" x="{516 - bw / 2:.1f}" y="122" font-size="13" '
                     f'text-anchor="middle" '
                     f'font-weight="700" style="fill:{INK}">T = {escape(ty)}</text></g>')
        path = f"M 532 250 C 566 250, 566 {y + 44}, 598 {y + 44}"
        parts.append(f'<path d="{path}" fill="none" stroke="{LINE}" stroke-width="2"/>')
        for d in range(5):
            start = lo + d * 5.5
            name = f"f{k}{d}"
            css += (f"@keyframes {name} {{ 0%, {start:.1f}% {{ offset-distance: 0%; opacity: 0; }} "
                    f"{start + 0.5:.1f}% {{ opacity: 1; }} "
                    f"{start + 10:.1f}% {{ offset-distance: 100%; opacity: 1; }} "
                    f"{start + 10.5:.1f}%, 100% {{ offset-distance: 100%; opacity: 0; }} }}\n"
                    f".{name} {{ offset-path: path('{path}'); opacity: 0; "
                    f"animation: {name} {loop}s linear infinite; }}\n")
            parts.append(f'<circle class="{name}" r="5" fill="{color}"/>')
    body = f"""
<text class="title" x="40" y="44">Write the residual once</text>
<text class="sub" x="40" y="68">Generic Rust runs the same code on plain and dual numbers: \
exact derivatives, no source transformation.</text>
<rect x="40" y="96" width="492" height="296" rx="12" fill="#070b17" stroke="{LINE}"/>
<circle cx="62" cy="116" r="5" fill="#ff5f57"/><circle cx="80" cy="116" r="5" fill="#febc2e"/>
<circle cx="98" cy="116" r="5" fill="#28c840"/>
<text class="mono muted" x="116" y="120" font-size="12">examples/snes-cavity/cavity.rs</text>
{''.join(lines)}
{''.join(parts)}
"""
    write("ad.svg", svg(960, 420, body, css))


def read_log(name):
    """Returns the rows of a bench.py log as dicts of (C, ox) times per column."""
    path = os.path.join(ROOT, "target", name)
    with open(path) as f:
        lines = f.read().splitlines()
    cols = lines[0].split()[4:]
    rows = []
    for line in lines[2:]:
        tok = line.split()
        if len(tok) < 5 or not tok[0].isdigit():
            continue
        row = {"np": int(tok[0]), "grid": tok[1], "config": tok[2], "its": tok[3]}
        rest = tok[4:]
        for c in cols:
            if rest[0] == "-":
                rest = rest[1:]
                continue
            row[c] = (float(rest[0]), float(rest[1]))
            rest = rest[3:]
        rows.append(row)
    return rows


def speed(ex2, ex19, gpu, ex5adj):
    """Each configuration as a dot at its oxpetsc to C time ratio, on a log axis."""
    groups = [
        ("ex2 linear solve, CPU", "KSPSolve", BLUE, ex2, None),
        ("ex2 total, CPU", "total", BLUE, ex2, None),
        ("ex19 nonlinear solve, CPU", "SNESSolve", VIOLET, ex19, None),
        ("ex19 total, CPU", "total", VIOLET, ex19, None),
        ("ex19 AD Jacobian vs C's FD", "SNESJacobianEval", AMBER, ex19, "newton+ad"),
        ("ex5adj adjoint, CPU", "TSAdjointStep", PINK, ex5adj, None),
        ("ex5adj forward and adjoint, CPU", "total", PINK, ex5adj, None),
        ("ex2 linear solve, GPU", "KSPSolve", TEAL, gpu, None),
        ("ex2 total, GPU", "total", TEAL, gpu, None),
    ]
    lo, hi = math.log2(0.25), math.log2(1.5)
    x0, x1 = 300, 900

    def px(r):
        return x0 + (math.log2(r) - lo) / (hi - lo) * (x1 - x0)

    top, rowh = 108, 50
    height = top + rowh * len(groups) + 70
    parts = [f'<rect x="{x0}" y="{top - 14}" width="{px(1) - x0:.1f}" '
             f'height="{rowh * len(groups) + 8}" fill="{GREEN}" opacity=".07"/>',
             f'<text x="{x0 + 8}" y="{top - 22}" font-size="13" style="fill:{GREEN}">'
             f'← oxpetsc faster</text>',
             f'<text x="{x1 - 8}" y="{top - 22}" font-size="13" text-anchor="end" '
             f'style="fill:{ORANGE}">C PETSc faster →</text>']
    base = top + rowh * len(groups) - 6
    for t in [0.25, 0.5, 0.75, 1, 1.25, 1.5]:
        x = px(t)
        dash = "" if t == 1 else ' stroke-dasharray="3 5"'
        width = 2 if t == 1 else 1
        color = TEXT if t == 1 else LINE
        parts.append(f'<line x1="{x:.1f}" y1="{top - 14}" x2="{x:.1f}" y2="{base}" '
                     f'stroke="{color}" stroke-width="{width}"{dash}/>')
        parts.append(f'<text x="{x:.1f}" y="{base + 20}" font-size="13" text-anchor="middle" '
                     f'class="muted">{t:g}×</text>')
    css = ("@keyframes drop { from { opacity: 0; transform: translateY(-14px); } "
           "to { opacity: 1; transform: none; } }\n"
           ".d { animation: drop .7s cubic-bezier(.2,.9,.3,1.3) both; }\n")
    for g, (label, event, color, rows, config) in enumerate(groups):
        y = top + g * rowh + 14
        ratios = sorted(r[event][1] / r[event][0] for r in rows
                        if event in r and (config is None or r["config"] == config))
        parts.append(f'<text x="40" y="{y + 5}" font-size="14" font-weight="600">'
                     f'{escape(label)}</text>')
        if not ratios:
            continue
        med = ratios[len(ratios) // 2] if len(ratios) % 2 else \
            0.5 * (ratios[len(ratios) // 2 - 1] + ratios[len(ratios) // 2])
        parts.append(f'<text x="40" y="{y + 23}" font-size="12" class="muted">median '
                     f'{med:.2f}×, {len(ratios)} configurations</text>')
        # A band from the fastest to the slowest run, and the runs as dots spread a little apart.
        lo_x, hi_x = px(max(ratios[0], 0.25)), px(min(ratios[-1], 1.5))
        parts.append(f'<rect class="d" x="{lo_x - 9:.1f}" y="{y - 9}" '
                     f'width="{hi_x - lo_x + 18:.1f}" '
                     f'height="18" rx="9" fill="{color}" fill-opacity=".18" '
                     f'style="animation-delay:{0.2 + g * 0.18:.2f}s"/>')
        for i, r in enumerate(ratios):
            x = px(min(max(r, 0.25), 1.5))
            delay = 0.25 + g * 0.18 + i * 0.03
            parts.append(f'<circle class="d" cx="{x:.1f}" cy="{y + (i % 3 - 1) * 4}" r="4" '
                         f'fill="{color}" fill-opacity=".8" '
                         f'style="animation-delay:{delay:.2f}s"/>')
        parts.append(f'<line x1="{px(med):.1f}" y1="{y - 12}" x2="{px(med):.1f}" y2="{y + 12}" '
                     f'stroke="{TEXT}" stroke-width="2" stroke-linecap="round"/>')
    body = f"""
<text class="title" x="40" y="44">Time against C PETSc</text>
<text class="sub" x="40" y="68">oxpetsc time ÷ C PETSc time per configuration (solver, \
grid, processes); best of 3 runs.</text>
{''.join(parts)}
<text x="40" y="{height - 22}" font-size="12" class="muted">CPU: Intel i7-11700KF, 1, 2, \
and 4 processes, C PETSc built with -O3 and OpenBLAS. GPU: NVIDIA RTX 3090, 1 process, \
C PETSc's CUDA build.</text>
"""
    write("speed.svg", svg(960, height, body, css))


# The headline speedups: C's time / oxpetsc's, the range over every timed configuration (solver,
# mesh, 1, 2, and 4 processes), as reported in README.md and docs/design.md.
HIGHLIGHTS = [
    ("Jacobians on the GPU", "ex19: AD on the device vs C's finite differences", 14, 50, AMBER),
    ("Finite element residuals", "ex12, ex17, ex45; simplices, quads, hexes, P1 to Q2", 3.3, 25,
     VIOLET),
    ("Direct solvers on the GPU", "ex2 LU and Cholesky whole runs vs C's CUDA build", 9.6, 24,
     TEAL),
    ("Finite elements on the GPU", "ex12, ex17 whole runs vs C's CUDA build", 4.8, 20, TEAL),
    ("Finite element Jacobians", "AD vs C's hand-written pointwise Jacobians", 1.4, 12, VIOLET),
    ("Multigrid on refined meshes", "ex12, ex17 whole runs vs PCMG on DMPlex", 3.3, 9.1, PINK),
    ("Finite volumes", "ex11 shallow water, whole runs", 3.6, 7.7, ORANGE),
    ("p-multigrid", "P2 and Q2 whole runs vs GAMG", 2.2, 7.7, PINK),
    ("Nonlinear solves on the GPU", "ex19 whole runs vs C's CUDA build", 2.1, 5.9, TEAL),
    ("ILU and Schwarz on the GPU", "ex2 whole runs vs C's CUDA build", 1.9, 3.7, TEAL),
    ("Smoothed aggregation on the GPU", "ex2 whole runs vs GAMG", 2.2, 3.2, TEAL),
    ("Stokes", "ex62 on refined meshes, velocity on multigrid vs GAMG", 1.6, 2.9, BLUE),
    ("Jacobians on the CPU", "ex19: AD vs C's finite differences", 2.0, 2.9, AMBER),
    ("Geometric multigrid on the GPU", "ex29 whole runs vs PCMG", 1.8, 2.1, TEAL),
    ("Krylov solves on the CPU", "ex2: the same algorithms, on par", 0.96, 1.08, MUTED),
]


def highlights():
    """Each area as a band from its smallest to its largest speedup, on a log axis."""
    lo, hi = math.log2(0.75), math.log2(64)
    x0, x1 = 420, 880

    def px(r):
        return x0 + (math.log2(r) - lo) / (hi - lo) * (x1 - x0)

    top, rowh = 112, 44
    base = top + rowh * len(HIGHLIGHTS) - 10
    height = base + 70
    parts = []
    for t in [1, 2, 4, 8, 16, 32, 64]:
        x = px(t)
        dash = "" if t == 1 else ' stroke-dasharray="3 5"'
        color = TEXT if t == 1 else LINE
        parts.append(f'<line x1="{x:.1f}" y1="{top - 16}" x2="{x:.1f}" y2="{base}" '
                     f'stroke="{color}" stroke-width="{2 if t == 1 else 1}"{dash}/>')
        parts.append(f'<text x="{x:.1f}" y="{base + 20}" font-size="13" text-anchor="middle" '
                     f'class="muted">{t}×</text>')
    parts.append(f'<text x="{px(1) + 8:.1f}" y="{top - 24}" font-size="13" '
                 f'style="fill:{GREEN}">oxpetsc faster →</text>')
    css = ("@keyframes grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }\n"
           ".g { transform-box: fill-box; transform-origin: left; "
           "animation: grow 1s cubic-bezier(.2,.8,.2,1) both; }\n")
    for i, (label, detail, a, b, color) in enumerate(HIGHLIGHTS):
        y = top + i * rowh + 10
        parts.append(f'<text x="40" y="{y}" font-size="15" font-weight="600">{escape(label)}'
                     f'</text><text x="40" y="{y + 17}" font-size="12" class="muted">'
                     f'{escape(detail)}</text>')
        # A faint track from 1x, and the band from the smallest to the largest speedup.
        if a > 1:
            parts.append(f'<rect x="{px(1):.1f}" y="{y - 6}" width="{px(a) - px(1):.1f}" '
                         f'height="16" rx="8" fill="{color}" fill-opacity=".14"/>')
        parts.append(f'<rect class="g" x="{px(a):.1f}" y="{y - 6}" width="{px(b) - px(a):.1f}" '
                     f'height="16" rx="8" fill="{color}" fill-opacity=".9" '
                     f'style="animation-delay:{0.15 + i * 0.08:.2f}s"/>')

        def fmt(v):
            return f"{v:.0f}" if v >= 10 else f"{v:.2f}" if v < 1.1 else f"{v:.1f}"

        span = f"{fmt(a)}–{fmt(b)}×"
        parts.append(f'<text x="{px(b) + 10:.1f}" y="{y + 7}" font-size="13" '
                     f'font-weight="700" style="fill:{color}">{span}</text>')
    body = f"""
<text class="title" x="40" y="44">Speedup over C PETSc</text>
<text class="sub" x="40" y="68">C PETSc time ÷ oxpetsc time; each band spans every timed \
configuration (solver, mesh, 1, 2, and 4 processes).</text>
{''.join(parts)}
<text x="40" y="{height - 22}" font-size="12" class="muted">CPU: Intel i7-11700KF, C PETSc \
built with -O3 and OpenBLAS. GPU: NVIDIA RTX 3090, C PETSc's CUDA build. Best of 3 runs.</text>
"""
    write("highlights.svg", svg(960, height, body, css))


def jacobian(ex19):
    """Jacobian time on the finer ex19 grid: C's finite differences, oxpetsc's, and AD."""
    grid = max(r["grid"] for r in ex19)
    data = []
    for np_ in sorted({r["np"] for r in ex19}):
        pick = {r["config"]: r for r in ex19 if r["np"] == np_ and r["grid"] == grid}
        fd, adr = pick["newton+ilu"]["SNESJacobianEval"], pick["newton+ad"]["SNESJacobianEval"]
        data.append((np_, [("C PETSc, finite differences", fd[0], ORANGE),
                           ("oxpetsc, finite differences", fd[1], BLUE),
                           ("oxpetsc, automatic differentiation", adr[1], VIOLET)]))
    vmax = max(v for _, bars in data for _, v, _ in bars)
    x0, x1, top = 210, 800, 104
    css = ("@keyframes grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }\n"
           ".g { transform-box: fill-box; transform-origin: left; "
           "animation: grow 1s cubic-bezier(.2,.8,.2,1) both; }\n")
    parts = []
    y = top
    for gi, (np_, bars) in enumerate(data):
        parts.append(f'<text x="40" y="{y + 40}" font-size="15" font-weight="700">'
                     f'{np_} process{"es" if np_ > 1 else ""}</text>')
        for bi, (label, v, color) in enumerate(bars):
            w = (x1 - x0) * v / vmax
            parts.append(f'<rect class="g" x="{x0}" y="{y}" width="{w:.1f}" height="22" rx="5" '
                         f'fill="{color}" '
                         f'style="animation-delay:{0.2 + gi * 0.25 + bi * 0.1:.2f}s"/>')
            ratio = v / bars[0][1]
            note = f' <tspan class="muted">({ratio:.2f}×)</tspan>' if bi else ""
            parts.append(f'<text x="{x0 + w + 8:.1f}" y="{y + 16}" font-size="13">'
                         f'{v * 1000:.0f} ms{note}</text>')
            y += 28
        y += 18
    legend = []
    lx = 40
    for label, _, color in data[0][1]:
        legend.append(f'<rect x="{lx}" y="{y + 4}" width="14" height="14" rx="3" fill="{color}"/>'
                      f'<text x="{lx + 20}" y="{y + 16}" font-size="13">{escape(label)}</text>')
        lx += 30 + len(label) * 7.2
    height = y + 48
    body = f"""
<text class="title" x="40" y="44">Exact Jacobians, faster than finite differences</text>
<text class="sub" x="40" y="68">Jacobian time in ex19, the driven cavity on a {grid} grid \
(4 unknowns per point), Intel i7-11700KF.</text>
{''.join(parts)}
{''.join(legend)}
"""
    write("jacobian.svg", svg(960, height, body, css))


def plain(text):
    """Sets the words between ⟦ and ⟧ upright, in the sans face, inside an equation."""
    return text.replace("⟦", '<tspan class="plain">').replace("⟧", "</tspan>")


def box(x, y, w, h, title, lines, color, mono_lines=True):
    """A card with a colored title and lines under it."""
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{CARD}" '
           f'stroke="{color}" stroke-width="1.5"/>',
           f'<text x="{x + 18}" y="{y + 28}" font-size="16" font-weight="700" '
           f'style="fill:{color}">{escape(title)}</text>']
    for k, line in enumerate(lines):
        cls = ' class="mono"' if mono_lines else ""
        size = 12.5
        if line.startswith("$"):  # an equation, set in a serif face
            cls, line, size = ' class="math"', line[1:], 15
        out.append(f'<text{cls} x="{x + 18}" y="{y + 54 + k * 20}" font-size="{size}" '
                   f'style="fill:{TEXT}">{plain(escape(line))}</text>')
    return "".join(out)


def arrow(x1, y1, x2, y2, color=LINE):
    return (f'<path d="M {x1} {y1} L {x2} {y2}" stroke="{color}" stroke-width="2" fill="none" '
            f'marker-end="url(#head)"/>')


HEAD = (f'<defs><marker id="head" markerWidth="10" markerHeight="8" refX="9" refY="4" '
        f'orient="auto"><path d="M0,0 L10,4 L0,8 z" fill="{MUTED}"/></marker></defs>')


MATH_CSS = (".math { font-family: Georgia, 'Times New Roman', serif; font-style: italic; }\n"
            f".plain {{ font-family: {SANS}; font-style: normal; font-size: 13px; }}\n")


def gradients():
    """One model function gives the solve, the record, and every derivative."""
    outs = [("Adjoint", "rec.adjoint", "$∂u(T)/∂u(0) ⟦and⟧ ∂u(T)/∂p", BLUE),
            ("Cost integrals", "rec.adjoint_with_cost", "$φ(u(T), p) + ∫₀ᵀ r(t, u, p) dt", TEAL),
            ("Tangents", "rec.tangent", "$∂u(t)/∂u(0), ∂u(t)/∂p ⟦forward in time⟧", AMBER),
            ("Hessian products", "rec.hessian_product", "$∇²φ·v ⟦by forward over reverse⟧", PINK)]
    parts = []
    parts.append(box(40, 150, 230, 120, "One model function",
                     ["$m(u) u′ = stiff(u) + nonstiff(u)", "generic over the scalar", "written once"],
                     ORANGE, mono_lines=False))
    parts.append(box(330, 150, 230, 120, "solve_recorded",
                     ["any integrator:", "RK, DIRK, ARKIMEX, BDF", "a record of every step"],
                     VIOLET, mono_lines=False))
    parts.append(arrow(272, 210, 326, 210))
    for k, (t, call, what, c) in enumerate(outs):
        y = 84 + k * 68
        parts.append(f'<rect x="620" y="{y}" width="300" height="58" rx="10" fill="{CARD}" '
                     f'stroke="{c}" stroke-width="1.5"/>')
        parts.append(f'<text x="636" y="{y + 24}" font-size="15" font-weight="700" '
                     f'style="fill:{c}">{escape(t)}</text>')
        parts.append(f'<text class="mono" x="904" y="{y + 24}" text-anchor="end" '
                     f'font-size="12" style="fill:{MUTED}">{escape(call)}</text>')
        math = what.startswith("$")
        parts.append(f'<text{' class="math"' if math else ""} x="636" y="{y + 45}" '
                     f'font-size="{15 if math else 13}">{plain(escape(what.lstrip("$")))}</text>')
        parts.append(arrow(562, 210, 616, y + 29))
    parts.append(f'<rect x="40" y="372" width="880" height="98" rx="12" fill="#070b17" '
                 f'stroke="{LINE}"/>')
    parts.append(f'<text x="60" y="398" font-size="15" font-weight="700" '
                 f'style="fill:{TEAL}">On the GPU (-device cuda)</text>')
    for k, line in enumerate([
        "Implicit stages, adjoints, tangents, and Hessian products run on the device; "
        "checkpoints stay in host memory.",
        "240,000 finite element nodes: adjoint 4.3 s, Hessian product 8.0 s, against 8.8 s and "
        "27.5 s on the host."]):
        parts.append(f'<text x="60" y="{424 + k * 22}" font-size="13.5">{escape(line)}</text>')
    body = f"""{HEAD}
<text class="title" x="40" y="44">Gradients from the same model</text>
<text class="sub" x="40" y="68">The adjoint is derived from a record of each step, so every integrator has one.</text>
{''.join(parts)}"""
    write("gradients.svg", svg(960, 494, body, MATH_CSS))


def traits():
    """Problems plug into the solvers through traits."""
    rows = [
        ("NonlinearProblem", [("GridResidual", "grids"), ("FeResidual", "finite elements")],
         ("Snes", "Newton with line search or trust region; multigrid from the problem"), BLUE),
        ("TimeProblem", [("GridOde", "grids"), ("FeOde", "finite elements"),
                         ("FvOde", "finite volumes")],
         ("Ts", "RK, DIRK, ARKIMEX, BDF, SSP; adjoints, tangents, Hessian products"), VIOLET),
    ]
    parts = []
    for r, (trait, impls, (solver, what), c) in enumerate(rows):
        y0 = 96 + r * 150
        parts.append(f'<rect x="350" y="{y0 + 20}" width="250" height="70" rx="12" fill="{CARD}" '
                     f'stroke="{c}" stroke-width="2"/>')
        parts.append(f'<text class="mono" x="475" y="{y0 + 52}" font-size="16" '
                     f'text-anchor="middle" font-weight="700" style="fill:{c}">{trait}</text>')
        parts.append(f'<text x="475" y="{y0 + 74}" font-size="12" text-anchor="middle" '
                     f'class="muted">a small trait</text>')
        for k, (name, kind) in enumerate(impls):
            y = y0 + k * 44 - (len(impls) - 2) * 22
            parts.append(f'<rect x="40" y="{y}" width="230" height="38" rx="10" fill="{CARD}" '
                         f'stroke="{LINE}"/>')
            parts.append(f'<text class="mono" x="56" y="{y + 24}" font-size="14" '
                         f'style="fill:{TEXT}">{name}</text>')
            parts.append(f'<text x="262" y="{y + 24}" font-size="12" text-anchor="end" '
                         f'class="muted">{kind}</text>')
            parts.append(arrow(272, y + 19, 346, y0 + 35 + (k + 0.5) * 40 / len(impls)))
        parts.append(arrow(602, y0 + 55, 656, y0 + 55))
        parts.append(f'<rect x="660" y="{y0 + 10}" width="260" height="90" rx="12" fill="{CARD}" '
                     f'stroke="{LINE}"/>')
        parts.append(f'<text class="mono" x="676" y="{y0 + 36}" font-size="15" '
                     f'font-weight="700" style="fill:{c}">{solver}</text>')
        words, line, lines = what.split(), "", []
        for w in words:
            if len(line) + len(w) > 36:
                lines.append(line)
                line = ""
            line += w + " "
        lines.append(line)
        assert len(lines) <= 3, lines
        for k, l in enumerate(lines):
            parts.append(f'<text x="676" y="{y0 + 56 + k * 16}" font-size="11.5" '
                         f'class="muted">{escape(l.strip())}</text>')
    body = f"""{HEAD}
<text class="title" x="40" y="44">Problems are traits</text>
<text class="sub" x="40" y="68">A new discretization implements a trait and gets the solvers, \
the adjoints, and the GPU paths.</text>
{''.join(parts)}"""
    write("traits.svg", svg(960, 420, body))


def grayscott(path):
    """Renders the v field of ts-grayscott -save_field."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap
    d = np.loadtxt(path)
    n = int(round(math.sqrt(len(d))))
    v = d[:, 3].reshape(n, n)
    cmap = LinearSegmentedColormap.from_list("brand", [INK, VIOLET, PINK, ORANGE, AMBER])
    fig = plt.figure(figsize=(6, 6), dpi=160)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(v, cmap=cmap, origin="lower", interpolation="bicubic")
    ax.axis("off")
    out = os.path.join(OUT, "grayscott.png")
    fig.savefig(out, facecolor=INK)
    print("wrote docs/img/grayscott.png")


def main():
    hero()
    stack()
    ad()
    highlights()
    gradients()
    traits()
    field = os.path.join(ROOT, "target", "grayscott.txt")
    if os.path.exists(field):
        grayscott(field)
    logs = [os.path.join(ROOT, "target", n) for n in
            ("bench-ex2.log", "bench-ex19.log", "bench-gpu-ex2.log", "bench-ex5adj.log")]
    if all(os.path.exists(p) for p in logs):
        ex2, ex19, gpu, ex5adj = (read_log(os.path.basename(p)) for p in logs)
        speed(ex2, ex19, gpu, ex5adj)
        jacobian(ex19)
    else:
        print("skipped the timing figures: run scripts/bench.py first")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
