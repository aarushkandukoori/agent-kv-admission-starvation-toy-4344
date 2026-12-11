"""Entry point for the toy demo. Run from the repo root with python3 src/run_demo.py

Toy illustration on synthetic data that the code generates (fixed seed).
Inspired by Namboori et al., "Tandem: Keeping Every Agent Program Fast with
Program-Aware KV Reuse" (arXiv:2612.14344). It sweeps the number of
concurrent agent programs on one toy GPU KV cache under two generic
admission rules and records KV reuse, the slowest program, completed
programs, and request wait against prompt length. All settings are the
toy's own choices.

The simulation and results.json need only the Python standard library.
The figure uses matplotlib when it is installed (pip install -r
requirements.txt). Without it, a plain standard-library PNG with the same
four panels (no text labels) is written instead, and a legend is printed.
"""
import json
import os
import struct
import sys
import zlib

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_MPL = True
except ImportError:
    HAVE_MPL = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import simulate, MEM_TOKENS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
CONCURRENCY = [4, 8, 16, 32, 48, 64]
POLICIES = ("skip", "fcfs")
LABELS = {"skip": "skip-ahead admission", "fcfs": "strict FCFS admission"}
STYLE = {"skip": dict(color="black", marker="o", linestyle="-"),
         "fcfs": dict(color="0.55", marker="s", linestyle="--")}
RGB = {"skip": (0, 0, 0), "fcfs": (140, 140, 140)}
HORIZON = 3600      # ticks (1 tick = 1 toy second)
SEED = 7
LONG = 30_000       # prompts at or above this count as long (toy threshold)
SHORT = 10_000      # prompts below this count as short (toy threshold)


def mean_wait_min(w, lo, hi):
    """Mean wait in toy minutes for prompts in [lo, hi), or "n/a" if there are none."""
    sel = [r[1] for r in w if lo <= r[0] < hi]
    return round(sum(sel) / len(sel) / 60, 2) if sel else "n/a"


def make_figure(res, cmax, path):
    """Four panels: reuse, worst program time, completions, wait vs prompt length."""
    plt.rcParams.update({"font.size": 7})
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.0), dpi=120)
    for pol in POLICIES:
        rs = [res[pol][c] for c in CONCURRENCY]
        axes[0, 0].plot(CONCURRENCY, [r["reuse"] for r in rs], label=LABELS[pol], **STYLE[pol])
        axes[0, 1].plot(CONCURRENCY, [r["worst"] / 60 for r in rs], label=LABELS[pol], **STYLE[pol])
        axes[1, 0].plot(CONCURRENCY, [r["done"] for r in rs], label=LABELS[pol], **STYLE[pol])
    axes[0, 0].set_ylabel("KV reuse (cached / all prompt tokens)")
    axes[0, 0].set_title("(a) KV reuse fraction", fontsize=8)
    axes[0, 1].set_ylabel("worst program time (toy min)")
    axes[0, 1].set_title("(b) slowest program (finished or still running)", fontsize=8)
    axes[1, 0].set_ylabel("programs completed")
    axes[1, 0].set_title("(c) programs completed in the horizon", fontsize=8)
    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.set_xlabel("concurrent programs C")
        ax.legend(fontsize=6)

    ax = axes[1, 1]
    for pol, mk in (("skip", "o"), ("fcfs", "x")):
        w = res[pol][cmax]["waits"]
        adm = [r for r in w if r[2] == 0]
        cen = [r for r in w if r[2] == 1]
        ax.scatter([r[0] / 1000 for r in adm], [r[1] / 60 for r in adm], s=4, marker=mk,
                   alpha=0.5, color=STYLE[pol]["color"], linewidths=0.6,
                   label=f"{pol}, admitted")
        if cen:
            ax.scatter([r[0] / 1000 for r in cen], [r[1] / 60 for r in cen], s=30, marker="^",
                       facecolors="none", edgecolors=STYLE[pol]["color"],
                       label=f"{pol}, still waiting at end")
    ax.set_xlabel("prompt length (thousand tokens)")
    ax.set_ylabel("wait before admission (toy min)")
    ax.set_title(f"(d) request wait vs prompt length, C = {cmax}", fontsize=8)
    ax.legend(fontsize=6)

    fig.suptitle("Toy simulation on synthetic data. Agent programs sharing one GPU KV cache",
                 fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Standard-library fallback figure (used only when matplotlib is missing).
# ---------------------------------------------------------------------------
class Canvas:
    """Minimal RGB raster with lines and square markers."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.px = bytearray(b"\xff" * (w * h * 3))

    def dot(self, x, y, c):
        if 0 <= x < self.w and 0 <= y < self.h:
            i = (y * self.w + x) * 3
            self.px[i:i + 3] = bytes(c)

    def line(self, x0, y0, x1, y1, c, dash=0):
        x0, y0, x1, y1 = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
        dx, dy = abs(x1 - x0), -abs(y1 - y0)
        sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
        err, n = dx + dy, 0
        while True:
            if not dash or (n // dash) % 2 == 0:
                self.dot(x0, y0, c)
            n += 1
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy

    def square(self, x, y, r, c, fill=True):
        x, y = int(round(x)), int(round(y))
        for i in range(-r, r + 1):
            for j in range(-r, r + 1):
                if fill or abs(i) == r or abs(j) == r:
                    self.dot(x + i, y + j, c)

    def save(self, path):
        row = self.w * 3
        raw = b"".join(b"\x00" + bytes(self.px[y * row:(y + 1) * row]) for y in range(self.h))

        def chunk(tag, data):
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

        with open(path, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n")
            f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0)))
            f.write(chunk(b"IDAT", zlib.compress(raw, 9)))
            f.write(chunk(b"IEND", b""))


def _panel(cv, rect, series, xmax, ymax):
    """Draw one panel. series: list of (points, rgb, kind) with kind line/dashed/dots/hollow."""
    left, top, right, bottom = rect
    xmax = xmax if xmax > 0 else 1.0
    ymax = ymax if ymax > 0 else 1.0

    def to_px(x, y):
        return (left + x / xmax * (right - left), bottom - y / ymax * (bottom - top))

    grid = (225, 225, 225)
    for k in range(1, 5):
        gy = bottom - k * (bottom - top) / 5
        cv.line(left, gy, right, gy, grid)
    cv.line(left, top, right, top, (0, 0, 0))
    cv.line(left, bottom, right, bottom, (0, 0, 0))
    cv.line(left, top, left, bottom, (0, 0, 0))
    cv.line(right, top, right, bottom, (0, 0, 0))
    for pts, c, kind in series:
        px = [to_px(x, y) for x, y in pts]
        if kind in ("line", "dashed"):
            for (a, b), (d, e) in zip(px, px[1:]):
                cv.line(a, b, d, e, c, dash=4 if kind == "dashed" else 0)
            for a, b in px:
                cv.square(a, b, 3, c)
        elif kind == "dots":
            for a, b in px:
                cv.square(a, b, 1, c)
        else:
            for a, b in px:
                cv.square(a, b, 5, c, fill=False)


def make_figure_fallback(res, cmax, path):
    """Same four panels as make_figure, drawn with the standard library only (no text)."""
    cv = Canvas(900, 640)
    rects = [(60, 40, 430, 290), (510, 40, 880, 290), (60, 350, 430, 600), (510, 350, 880, 600)]
    xmax = float(max(CONCURRENCY))
    kinds = {"skip": "line", "fcfs": "dashed"}
    for i, (key, scale) in enumerate((("reuse", 1.0), ("worst", 60.0), ("done", 1.0))):
        series = [([(c, res[pol][c][key] / scale) for c in CONCURRENCY], RGB[pol], kinds[pol])
                  for pol in POLICIES]
        ymax = 1.0 if key == "reuse" else 1.05 * max(y for s in series for _, y in s[0])
        _panel(cv, rects[i], series, xmax, ymax)
    series = []
    for pol in POLICIES:
        w = res[pol][cmax]["waits"]
        series.append(([(r[0] / 1000, r[1] / 60) for r in w if r[2] == 0], RGB[pol], "dots"))
        series.append(([(r[0] / 1000, r[1] / 60) for r in w if r[2] == 1], RGB[pol], "hollow"))
    allpts = [p for s in series for p in s[0]] or [(1.0, 1.0)]
    _panel(cv, rects[3], series, 1.05 * max(p[0] for p in allpts),
           1.05 * max(p[1] for p in allpts), )
    cv.save(path)
    print("matplotlib not found, wrote a plain fallback figure without text labels.")
    print("  Panels: top-left KV reuse (y 0..1), top-right worst program time (toy min),")
    print("  bottom-left programs completed, bottom-right wait (toy min) vs prompt length")
    print(f"  (thousand tokens) at C = {cmax}. x axes of the first three panels run 0..{int(xmax)}.")
    print("  Black solid = skip-ahead, grey dashed = strict FCFS; hollow squares = still waiting.")
    print("  For the labelled figure: pip install -r requirements.txt")


def main():
    """Run the sweep, print a summary, write results.json and figure.png."""
    os.makedirs(OUT, exist_ok=True)
    res = {pol: {c: simulate(c, pol, HORIZON, SEED) for c in CONCURRENCY} for pol in POLICIES}

    print(f"Toy simulation on synthetic data. GPU KV capacity {MEM_TOKENS} tokens, "
          f"horizon {HORIZON // 60} toy minutes, seed {SEED}.")
    print(f"{'policy':<6} {'C':>3} {'KV reuse':>9} {'done':>5} {'mean min':>9} {'worst min':>10}")
    for pol in POLICIES:
        for c in CONCURRENCY:
            r = res[pol][c]
            print(f"{pol:<6} {c:>3} {r['reuse']:>9.3f} {r['done']:>5d} "
                  f"{r['mean'] / 60:>9.1f} {r['worst'] / 60:>10.1f}")

    cmax = CONCURRENCY[-1]
    summary = {"C_max": cmax, "horizon_min": HORIZON // 60}
    for pol in POLICIES:
        r = res[pol][cmax]
        summary[f"{pol}_reuse"] = round(r["reuse"], 3)
        summary[f"{pol}_worst_min"] = round(r["worst"] / 60, 1)
        summary[f"{pol}_done"] = r["done"]
        summary[f"{pol}_wait_long_min"] = mean_wait_min(r["waits"], LONG, float("inf"))
        summary[f"{pol}_wait_short_min"] = mean_wait_min(r["waits"], 0, SHORT)

    print(f"At C = {cmax}, mean wait in toy minutes (still-waiting requests counted to the end):")
    for pol in POLICIES:
        print(f"  {LABELS[pol]}: prompts >= {LONG} tokens: {summary[pol + '_wait_long_min']}, "
              f"prompts < {SHORT} tokens: {summary[pol + '_wait_short_min']}")

    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    fig_path = os.path.join(OUT, "figure.png")
    if HAVE_MPL:
        make_figure(res, cmax, fig_path)
    else:
        make_figure_fallback(res, cmax, fig_path)
    print("Wrote results/results.json and results/figure.png")


if __name__ == "__main__":
    main()
