"""Consistency checks on the published (PDF-read) values. Needs only NumPy and the CSV files in this folder.

Run:  python checks.py
"""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / "Polymers-2026-PMC13417098-10.3390--polym18141733-plotted-dots-metamaterial-figures.csv", encoding="utf-8")))
comp = list(csv.DictReader(open(HERE / "compare.csv", encoding="utf-8")))
bars = list(csv.DictReader(open(HERE / "histogram.csv", encoding="utf-8")))
ticks = {}
for r in csv.DictReader(open(HERE / "axes.csv", encoding="utf-8")):
    ticks.setdefault((r["figure"], r["panel"], r["axis"]), []).append((float(r["tick_pt"]), float(r["tick_label"])))
scale = {k: abs(np.polyfit(*zip(*v), 1)[0]) for k, v in ticks.items()}   # axis units per pt


def grp(fig, panel, group):
    s = [r for r in rows if (r["figure"], r["panel"], r["group"]) == (fig, panel, group)]
    return np.array([float(r["x"]) for r in s]), np.array([float(r["y"]) for r in s])


print("1. Largest |published - generated| per panel, in pt of the printed position (compare.csv)")
for key in sorted({(r["figure"], r["panel"]) for r in comp}):
    d = [max(abs(float(r["x_diff"])) / scale[(key[0], key[1], "x")], abs(float(r["y_diff"])) / scale[(key[0], key[1], "y")])
         for r in comp if (r["figure"], r["panel"]) == key]
    print(f"   {key[0]}{key[1]}: {len(d)} items, largest {max(d):.4f} pt")

print("\n2. Does another seed fit? Dots within 0.01 pt of the same recipe, seeds 0-199 (x axis of the first run of each figure)")
def recipes(seed):
    r = np.random.default_rng(seed); r.normal(size=800); f1 = r.uniform(0.05, 1.2, 600)
    r = np.random.default_rng(seed); f2 = r.uniform(-0.35, 0.45, 220)
    r = np.random.default_rng(seed); r.normal(size=(400, 2)); f5 = r.uniform(-1.6, 1.6, (600, 2))[:, 0]
    r = np.random.default_rng(seed); f7 = r.uniform(0.2, 0.9, 800)
    return f1, f2, f5, f7
tests = [("Figure 1c teal x (seed 11)", ("Figure 1", "c", "OPERA (diverse)"), 0, 11),
         ("Figure 2f x (seed 21)", ("Figure 2", "f", "parity"), 1, 21),
         ("Figure 5a teal x (seed 8)", ("Figure 5", "a", "OPERA dataset"), 2, 8),
         ("Figure 7e x (seed 3)", ("Figure 7", "e", "OPERA"), 3, 3)]
counts = {t[0]: {} for t in tests}
for seed in range(200):
    out = recipes(seed)
    for name, key, i, _ in tests:
        x = grp(*key)[0]
        counts[name][seed] = int((np.abs(x - out[i]) <= 0.01 * scale[(key[0], key[1], "x")]).sum())
for name, key, i, seed in tests:
    others = max(v for s, v in counts[name].items() if s != seed)
    print(f"   {name}: {counts[name][seed]} of {len(grp(*key)[0])} dots; best other seed in 0-199: {others}")

print("\n3. R2 printed on the panels vs R2 of the plotted points (R2 = 1 - SSE/SST of y about x; Figure 4: target vs achieved)")
for fig, panel, group, printed in (("Figure 2", "f", "parity", 0.912), ("Figure 4", "d", "Exeff", 0.993),
                                   ("Figure 4", "e", "nueff", 0.925), ("Figure 4", "f", "rho", 0.981)):
    x, y = grp(fig, panel, group)
    r2 = 1 - ((y - x) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print(f"   {fig}{panel}: printed R2 = {printed}, R2 of the plotted points = {r2:.4f}, n = {len(x)}")

print("\n4. Number of plotted points vs the numbers in the captions")
print(f"   Figure 2f caption: 'Ntest=2000'; dots plotted: {len(grp('Figure 2', 'f', 'parity')[0])}")
print(f"   Figure 4d-f caption: 'N=180'; dots plotted per panel: {len(grp('Figure 4', 'd', 'Exeff')[0])}")
print(f"   Figure 7e: dots plotted: {len(grp('Figure 7', 'e', 'OPERA')[0])}; Figure 1c: {len(grp('Figure 1', 'c', 'OPERA (diverse)')[0])} teal, "
      f"{len(grp('Figure 1', 'c', 'Original (biased)')[0])} grey")

print("\n5. Figure 1c: values above the base-polymer modulus (1.0 on both axes, 'normalized by E0')")
for g in ("OPERA (diverse)", "Original (biased)"):
    x, y = grp("Figure 1", "c", g)
    print(f"   {g}: {int((x > 1.0).sum())} with Ex > 1, {int((y > 1.0).sum())} with Ey > 1, {int(((x > 1.0) | (y > 1.0)).sum())} of {len(x)} with either; "
          f"max {x.max():.4f} (x), {y.max():.4f} (y); {int((x > 1.2499).sum() + (y > 1.2499).sum())} values at exactly 1.25")
x, y = grp("Figure 1", "c", "OPERA (diverse)")
print(f"   teal: x range {x.min():.3f}-{x.max():.3f}, y range {y.min():.3f}-{y.max():.3f}, correlation x,y = {np.corrcoef(x, y)[0, 1]:.3f}")

print("\n6. Figure 5a, 'PCA of the property space': are the two axes uncorrelated, with PC1 the larger variance?")
px, py = zip(*[grp("Figure 5", "a", g) for g in ("Original dataset", "OPERA dataset")])
ax_, ay_ = np.concatenate(px), np.concatenate(py)
print(f"   all 1000 points: var(PC1) = {ax_.var():.4f}, var(PC2) = {ay_.var():.4f}, corr = {np.corrcoef(ax_, ay_)[0, 1]:.4f}")
for g, (a, b) in zip(("Original dataset", "OPERA dataset"), zip(px, py)):
    print(f"   {g}: var(PC1) = {a.var():.4f}, var(PC2) = {b.var():.4f}, corr = {np.corrcoef(a, b)[0, 1]:.4f}, "
          f"range PC1 {a.min():.3f} to {a.max():.3f}, PC2 {b.min():.3f} to {b.max():.3f}")

print("\n7. Figure 5b: sample sizes implied by the bar heights (density = count / (N * bin width))")
for g in ("Original", "OPERA"):
    b = [r for r in bars if r["group"] == g]
    w = np.array([float(r["x_right"]) - float(r["x_left"]) for r in b])
    h = np.array([float(r["height"]) for r in b])
    for N in range(100, 20001):
        c = h * w * N
        if np.abs(c - np.round(c)).max() < 0.03:
            print(f"   {g}: {len(b)} bars of width {w[0]:.5f}; N = {N} gives integer counts (largest deviation {np.abs(c - np.round(c)).max():.3f}), counts sum to {int(np.round(c).sum())}")
            break

print("\n8. Figure 7e: ratio Ex/Ey against the 'Target ratio=5' line")
x, y = grp("Figure 7", "e", "OPERA")
print(f"   dots: {len(x)}, y from {y.min():.3f} to {y.max():.3f}, {int((y > 5).sum())} above 5; y >= 1 + x for all dots: {bool((y >= 1 + x - 1e-3).all())}")

print("\n9. Stream bookkeeping: 64-bit words consumed by the normal draws that precede the uniform draws")
def words_used(seed, draw):
    g = np.random.default_rng(seed)
    draw(g)
    state = g.bit_generator.state["state"]["state"]
    h = np.random.default_rng(seed)
    n = 0
    while h.bit_generator.state["state"]["state"] != state:
        h.bit_generator.random_raw()
        n += 1
    return n
print(f"   Figure 1c, seed 11: 800 normal draws use {words_used(11, lambda g: g.normal(size=800))} words (teal uniform draws start at stream position 819)")
print(f"   Figure 5a, seed 8: 400 x 2 normal draws use {words_used(8, lambda g: g.normal(size=(400, 2)))} words (teal uniform draws start at stream position 812)")
