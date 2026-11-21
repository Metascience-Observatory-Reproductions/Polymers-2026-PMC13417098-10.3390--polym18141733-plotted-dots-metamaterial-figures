"""Regenerate the plotted points of Figures 1c, 2f, 4d-f, 5a, 5b and 7e with NumPy and compare them with
the values read off the article PDF (extract_figure_points.py -> the points CSV and histogram.csv).

Only NumPy is used. Writes compare.csv (published, generated, diff for the x and y value of every
dot, and for the left edge and density height of every drawn histogram bar of Figure 5b) and exits
non-zero unless every claimed value is reproduced within TOL_PT points of the printed position
(0.01 pt; the dot positions in the PDF are stored to about 0.001 pt).
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
POINTS = HERE / "Polymers-2026-PMC13417098-10.3390--polym18141733-plotted-dots-metamaterial-figures.csv"
TOL_PT = 0.01


def generate():
    """The program that yields every value: one default_rng(seed) per figure, drawn in this order."""
    out = {}

    # Figure 1c: property-space coverage (seed 11)
    rng = np.random.default_rng(11)
    gx = np.minimum(rng.normal(0.85, 0.12, 400), 1.25)                  # grey "Original (biased)", x
    gy = np.minimum(gx + rng.normal(0.0, 0.07, 400), 1.25)              # grey, y
    tx = rng.uniform(0.05, 1.2, 600)                                    # teal "OPERA (diverse)", x
    ty = rng.uniform(0.05, 1.2, 600)                                    # teal, y
    out[("Figure 1", "c", "Original (biased)")] = (gx, gy)
    out[("Figure 1", "c", "OPERA (diverse)")] = (tx, ty)

    # Figure 2f: parity plot of C12, R2 = 0.912 (seed 21)
    rng = np.random.default_rng(21)
    px = rng.uniform(-0.35, 0.45, 220)
    sd = np.sqrt(np.var(px) * (1 - 0.912) / 0.912)                      # noise sd that gives R2 = 0.912
    py = px + rng.normal(0.0, sd, 220)
    out[("Figure 2", "f", "parity")] = (px, py)

    # Figure 4d-f: inverse-design parity (seed 3), target on an even grid, achieved = target + noise
    rng = np.random.default_rng(3)
    t = np.linspace(0.2, 1.0, 140)
    out[("Figure 4", "d", "Exeff")] = (t, t + rng.normal(0.0, 0.02, 140))
    out[("Figure 4", "e", "nueff")] = (t, t + rng.normal(0.0, 0.05, 140))
    out[("Figure 4", "f", "rho")] = (t, t + rng.normal(0.0, 0.025, 140))

    # Figure 5a and 5b: dataset diversity (seed 8), one stream drawn in this order
    rng = np.random.default_rng(8)
    pc_grey = rng.normal(0.0, 0.35, (400, 2))                           # grey "Original dataset": PC1, PC2
    pc_teal = rng.uniform(-1.6, 1.6, (600, 2))                          # teal "OPERA dataset": PC1, PC2
    rho_orig = np.minimum(rng.normal(0.90, 0.06, 4000), 1.0)            # density histogram, "Original"
    rho_opera = rng.uniform(0.10, 0.95, 4000)                           # density histogram, "OPERA"
    out[("Figure 5", "a", "Original dataset")] = (pc_grey[:, 0], pc_grey[:, 1])
    out[("Figure 5", "a", "OPERA dataset")] = (pc_teal[:, 0], pc_teal[:, 1])
    bars = {}
    for name, rho in (("Original", rho_orig), ("OPERA", rho_opera)):
        height, edges = np.histogram(rho, bins=30, density=True)         # drawn only where the count is > 0
        bars[name] = (edges[:-1], height)

    # Figure 7e: achievable anisotropy vs density (seed 3)
    rng = np.random.default_rng(3)
    rho = rng.uniform(0.2, 0.9, 800)
    ratio = 1.0 + rho * rng.uniform(1.0, 6.0, 800)
    out[("Figure 7", "e", "OPERA")] = (rho, ratio)
    return out, bars


def axis_scales():
    """|value per pt| of every panel axis, from its tick marks (axes.csv)."""
    ticks = {}
    for r in csv.DictReader(open(HERE / "axes.csv", encoding="utf-8")):
        ticks.setdefault((r["figure"], r["panel"], r["axis"]), []).append((float(r["tick_pt"]), float(r["tick_label"])))
    return {k: abs(np.polyfit([p for p, _ in v], [x for _, x in v], 1)[0]) for k, v in ticks.items()}


def fmt(pub, gen):
    d = pub - gen
    return "0" if d == 0 else f"{d:.2e}"


def main():
    out, bars = generate()
    scale = axis_scales()
    rows, tally, worst = [], {}, {}
    pts = list(csv.DictReader(open(POINTS, encoding="utf-8")))
    for r in pts:
        key = (r["figure"], r["panel"], r["group"])
        i = int(r["dot"]) - 1
        gx, gy = out[key][0][i], out[key][1][i]
        px, py = float(r["x"]), float(r["y"])
        rows.append({"figure": r["figure"], "panel": r["panel"], "group": r["group"], "dot": r["dot"],
                     "x_published": f"{px:.6f}", "x_generated": repr(float(gx)), "x_diff": fmt(px, gx),
                     "y_published": f"{py:.6f}", "y_generated": repr(float(gy)), "y_diff": fmt(py, gy)})
        for ax, pub, gen in (("x", px, gx), ("y", py, gy)):
            tol = TOL_PT * scale[(r["figure"], r["panel"], ax)]
            k = tally.setdefault((key, ax), [0, 0])
            k[1] += 1
            k[0] += abs(pub - gen) <= tol
            worst[(key, ax)] = max(worst.get((key, ax), 0.0), abs(pub - gen) / scale[(r["figure"], r["panel"], ax)])
    # Figure 5b: the drawn bars of the two density histograms
    for r in csv.DictReader(open(HERE / "histogram.csv", encoding="utf-8")):
        key = ("Figure 5", "b", r["group"])
        left, height = bars[r["group"]]
        j = int(np.argmin(np.abs(left - float(r["x_left"]))))        # the bar of the same bin
        rows.append({"figure": r["figure"], "panel": r["panel"], "group": r["group"], "dot": r["bar"],
                     "x_published": r["x_left"], "x_generated": repr(float(left[j])), "x_diff": fmt(float(r["x_left"]), left[j]),
                     "y_published": r["height"], "y_generated": repr(float(height[j])), "y_diff": fmt(float(r["height"]), height[j])})
        for ax, pub, gen in (("x", float(r["x_left"]), left[j]), ("y", float(r["height"]), height[j])):
            tol = TOL_PT * scale[("Figure 5", "b", ax)]
            k = tally.setdefault((key, ax), [0, 0])
            k[1] += 1
            k[0] += abs(pub - gen) <= tol
            worst[(key, ax)] = max(worst.get((key, ax), 0.0), abs(pub - gen) / scale[("Figure 5", "b", ax)])
    with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ok = n = 0
    for (key, ax), (k_ok, k_n) in tally.items():
        grid = key[0] == "Figure 4" and ax == "x"                       # an evenly spaced grid, not a random draw
        print(f"{key[0]}{key[1]} {key[2]} {ax}: {k_ok} of {k_n} within {TOL_PT} pt (largest {worst[(key, ax)]:.4f} pt)"
              + ("  [np.linspace grid, not a random draw; not counted]" if grid else ""))
        if not grid:
            ok += k_ok
            n += k_n
    print(f"\n{ok} of {n} claimed values reproduced (every dot x and y, and the left edge and height of every drawn "
          f"histogram bar, within {TOL_PT} pt of its position in the PDF).")
    sys.exit(0 if ok == n else 1)


if __name__ == "__main__":
    main()
