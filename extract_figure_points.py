"""Read the plotted dots and histogram bars of the scatter figures out of the article PDF.

Needs PyMuPDF (`pip install pymupdf`) and the article PDF saved as
sources/10.3390--polym18141733.pdf (open access, not redistributed with this repository).
Writes three CSV files that the other scripts read:

  axes.csv        the tick marks of each panel (PDF position in pt and tick label)
  <name>.csv      one row per plotted dot: figure, panel, group, dot number (drawing order),
                  PDF x and y position (pt) and the x / y value read off the axes
  histogram.csv   one row per drawn histogram bar of Figure 5b (edges and density height)

How it works. The figures are vector graphics: every dot is a filled circle drawn as four Bezier
curves (about 1.3-1.5 pt wide) and its centre is the centre of its bounding box. A panel's axes
are calibrated from its tick marks (short black line segments) and the numeric tick labels next to
them: value = a + b * position, fitted by least squares per axis (the largest tick residual is
printed). Dots are kept in the order in which the PDF draws them, which is the order of the plotted
arrays. Legend markers are drawn after the data (or lie outside the panel boxes) and are not exported.

Run:  python extract_figure_points.py
"""

import csv
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--polym18141733.pdf"
NAME = "Polymers-2026-PMC13417098-10.3390--polym18141733-plotted-dots-metamaterial-figures"
OUT = HERE / f"{NAME}.csv"
AXES = HERE / "axes.csv"
BARS = HERE / "histogram.csv"

TEAL = (0.16, 0.62, 0.56)
GREY = (0.6, 0.63, 0.65)

# figure, panel, page, box (x0, y0, x1, y1 in pt around the panel's frame and tick marks),
# groups: (name, fill colour or None for every colour, number of dots expected)
PANELS = [
    ("Figure 1", "c", 4, (365, 175, 511, 290), [("Original (biased)", GREY, 400), ("OPERA (diverse)", TEAL, 600)]),
    ("Figure 2", "f", 6, (420, 195, 530, 300), [("parity", TEAL, 220)]),
    ("Figure 4", "d", 8, (180, 340, 304, 440), [("Exeff", (0.1, 0.62, 0.54), 140)]),
    ("Figure 4", "e", 8, (315, 340, 439, 440), [("nueff", (0.82, 0.29, 0.36), 140)]),
    ("Figure 4", "f", 8, (450, 340, 574, 440), [("rho", (0.18, 0.42, 0.24), 140)]),
    ("Figure 5", "a", 10, (180, 420, 296, 545), [("Original dataset", GREY, 400), ("OPERA dataset", TEAL, 600)]),
    ("Figure 7", "e", 13, (290, 495, 380, 590), [("OPERA", None, 800)]),
]
HIST = ("Figure 5", "b", 10, (310, 430, 430, 548))


def num(s):
    s = s.replace("−", "-").replace("–", "-")
    return float(s) if re.fullmatch(r"-?\d+(\.\d+)?", s) else None


def calibrate(page, box):
    """Tick positions and labels of one panel, and the linear maps value = a + b * position."""
    x0, y0, x1, y1 = box
    words = [(w, num(w[4])) for w in page.get_text("words")]
    words = [(w, v) for w, v in words if v is not None and x0 - 20 <= w[0] <= x1 and y0 <= w[1] <= y1 + 15]
    xt, yt = [], []
    for d in page.get_drawings(extended=True):
        if d.get("type") in ("clip", "group") or "".join(i[0] for i in d["items"]) != "l":
            continue
        r = d["rect"]
        if not (x0 <= r.x0 <= x1 and y0 <= r.y0 <= y1):
            continue
        if r.width == 0 and 1 < r.height < 2.5:  # vertical tick of the x axis
            lab = [v for w, v in words if abs((w[0] + w[2]) / 2 - r.x0) < 2.5 and 0 < w[1] - r.y1 < 8]
            if lab:
                xt.append((r.x0, lab[0]))
        elif r.height == 0 and 1 < r.width < 2.5:  # horizontal tick of the y axis
            lab = [v for w, v in words if abs((w[1] + w[3]) / 2 - r.y0) < 2.5 and 0 < r.x0 - w[2] < 8]
            if lab:
                yt.append((r.y0, lab[0]))
    maps = {}
    for nm, t in (("x", xt), ("y", yt)):
        t = sorted(set(t))
        pos = np.array([p for p, _ in t])
        val = np.array([v for _, v in t])
        b, a = np.polyfit(pos, val, 1)
        maps[nm] = (a, b, t, float(np.abs(a + b * pos - val).max()))
    return maps


def circles(page):
    out, order = [], 0
    for d in page.get_drawings(extended=True):
        if d.get("type") in ("clip", "group"):
            continue
        order += 1
        r = d["rect"]
        if (d["type"] == "f" and "".join(i[0] for i in d["items"]) == "cccccccc" and 0.8 < r.width < 2.5
                and abs(r.width - r.height) < 0.05):
            out.append({"order": order, "x": (r.x0 + r.x1) / 2, "y": (r.y0 + r.y1) / 2,
                        "fill": tuple(round(float(v), 2) for v in d["fill"])})
    return out


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    doc = fitz.open(str(PDF))
    rows, axes_rows = [], []
    for fig, panel, pno, box, groups in PANELS:
        page = doc[pno - 1]
        maps = calibrate(page, box)
        for nm in "xy":
            a, b, t, res = maps[nm]
            print(f"{fig}{panel} {nm} axis: {len(t)} ticks, value = {a:.5f} + {b:.6f} * pt, largest tick residual {res:.5f}")
            for p, v in t:
                axes_rows.append({"figure": fig, "panel": panel, "axis": nm, "tick_pt": f"{p:.4f}", "tick_label": f"{v:g}"})
        x0, y0, x1, y1 = box
        dots = [d for d in circles(page) if x0 <= d["x"] <= x1 and y0 <= d["y"] <= y1]
        for name, fill, n in groups:
            g = sorted([d for d in dots if fill is None or d["fill"] == fill], key=lambda d: d["order"])
            if len(g) > n:  # a legend marker drawn after the data (it lies inside the box): keep the first n
                print(f"{fig}{panel} {name}: {len(g) - n} dot(s) drawn after the data left out (legend marker)")
                g = g[:n]
            if len(g) != n:
                sys.exit(f"{fig}{panel} {name}: found {len(g)} dots, expected {n}")
            for i, d in enumerate(g, 1):
                rows.append({"figure": fig, "panel": panel, "page": pno, "group": name, "dot": i,
                             "x_pt": f"{d['x']:.4f}", "y_pt": f"{d['y']:.4f}",
                             "x": f"{maps['x'][0] + maps['x'][1] * d['x']:.6f}",
                             "y": f"{maps['y'][0] + maps['y'][1] * d['y']:.6f}"})
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # histogram bars of Figure 5b: filled rectangles standing on the zero line
    fig, panel, pno, box = HIST
    page = doc[pno - 1]
    maps = calibrate(page, box)
    for nm in "xy":
        a, b, t, res = maps[nm]
        print(f"{fig}{panel} {nm} axis: {len(t)} ticks, value = {a:.5f} + {b:.6f} * pt, largest tick residual {res:.5f}")
        for p, v in t:
            axes_rows.append({"figure": fig, "panel": panel, "axis": nm, "tick_pt": f"{p:.4f}", "tick_label": f"{v:g}"})
    ya, yb = maps["y"][0], maps["y"][1]
    base = -ya / yb  # PDF position of density 0
    xa, xb = maps["x"][0], maps["x"][1]
    bar_rows = []
    x0, y0, x1, y1 = box
    for name, fill in (("Original", GREY), ("OPERA", TEAL)):
        bars = []
        for d in page.get_drawings(extended=True):
            if d.get("type") in ("clip", "group"):
                continue
            r = d["rect"]
            if (d["type"] == "f" and len(d["items"]) == 1 and d["items"][0][0] == "re"
                    and tuple(round(float(v), 2) for v in d["fill"]) == fill and r.width < 5
                    and x0 <= r.x0 <= x1 and y0 <= r.y0 <= y1 and abs(r.y1 - base) < 0.2):
                bars.append(r)
        for i, r in enumerate(sorted(bars, key=lambda r: r.x0), 1):
            bar_rows.append({"figure": fig, "panel": panel, "group": name, "bar": i,
                             "x_left": f"{xa + xb * r.x0:.6f}", "x_right": f"{xa + xb * r.x1:.6f}",
                             "height": f"{ya + yb * r.y0:.6f}"})
    with open(BARS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(bar_rows[0]))
        w.writeheader()
        w.writerows(bar_rows)
    with open(AXES, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(axes_rows[0]))
        w.writeheader()
        w.writerows(axes_rows)
    counts = {}
    for r in rows:
        counts[(r["figure"] + r["panel"], r["group"])] = counts.get((r["figure"] + r["panel"], r["group"]), 0) + 1
    print(f"wrote {OUT.name}: {len(rows)} dots in {len(counts)} groups; {BARS.name}: {len(bar_rows)} bars; {AXES.name}")


if __name__ == "__main__":
    main()
