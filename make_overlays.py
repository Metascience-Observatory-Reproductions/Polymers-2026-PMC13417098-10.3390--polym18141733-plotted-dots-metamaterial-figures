"""Overlay the generated values on the scatter figures of the article PDF.

For each figure: left, the panel(s) as published; right, the same crop with
  - a red ring around every published dot (or histogram bar top) that replay.py reproduces,
  - a black + at the generated value, drawn at the point's own position on the other axis
    and at the generated value's position on the matched axis (same axis calibration as the
    extraction; read from axes.csv),
  - a grey ring around every extracted point that is not reproduced (none at present),
  - a small label on each reproduced group with its stream draws and constants.

Writes overlays/figure_1_overlay.png, figure_2_overlay.png, figure_4_overlay.png, figure_5_overlay.png,
figure_7_overlay.png and one close-up (figure_1_zoom_opera_teal.png). Needs PyMuPDF, NumPy and
matplotlib. Run replay.py first: it writes compare.csv.
"""

import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--polym18141733.pdf"
POINTS = HERE / "Polymers-2026-PMC13417098-10.3390--polym18141733-plotted-dots-metamaterial-figures.csv"
OUT = HERE / "overlays"
ZOOM = 6          # render scale (pixels per pt)
TOL_PT = 0.01     # same tolerance as replay.py
RED = "#d62728"

# figure -> page, crop (pt), panels, title, labels: (figure, panel, group) -> (text, text position in pt)
FIGS = {
    "1": dict(page=4, clip=(345, 165, 595, 298), title="Figure 1c", seed="default_rng(11)",
              labels={("Figure 1", "c", "Original (biased)"): ("draws 0-799: normal(0.85, 0.12),\nthen + normal(0, 0.07)\n(clipped at 1.25)", (520, 268)),
                      ("Figure 1", "c", "OPERA (diverse)"): ("uniform draws 819-1418 (x)\nand 1419-2018 (y):\n0.05 + 1.15 u", (520, 188))}),
    "2": dict(page=6, clip=(409, 193, 545, 305), title="Figure 2f", seed="default_rng(21)",
              labels={("Figure 2", "f", "parity"): ("x: uniform(-0.35, 0.45)\ny: x + normal(0, sd), sd = 0.0725\n(var(x)(1-R2)/R2, R2 = 0.912)", (481, 262))}),
    "4": dict(page=8, clip=(170, 325, 585, 447), title="Figure 4d-f", seed="default_rng(3)",
              labels={("Figure 4", "d", "Exeff"): ("draws 0-139\nx + normal(0, 0.02)", (232, 412)),
                      ("Figure 4", "e", "nueff"): ("draws 140-279\nx + normal(0, 0.05)", (367, 412)),
                      ("Figure 4", "f", "rho"): ("draws 280-419\nx + normal(0, 0.025)", (502, 412))}),
    "5": dict(page=10, clip=(55, 416, 432, 552), title="Figure 5a-b", seed="default_rng(8)",
              labels={("Figure 5", "a", "Original dataset"): ("normal(0, 0.35) x 800\ndraws 0-799", (58, 470)),
                      ("Figure 5", "a", "OPERA dataset"): ("uniform draws 812-2011:\n-1.6 + 3.2 u", (58, 500)),
                      ("Figure 5", "b", "Original"): ("normal(0.90, 0.06)\nx 4000, max 1", (344, 489)),
                      ("Figure 5", "b", "OPERA"): ("uniform(0.1, 0.95)\nx 4000", (344, 471))}),
    "7": dict(page=13, clip=(270, 489, 396, 600), title="Figure 7e", seed="default_rng(3)",
              labels={("Figure 7", "e", "OPERA"): ("x: uniform(0.2, 0.9)\ny: 1 + x * uniform(1, 6)", (312, 510))}),
}


def axis_maps():
    ticks = {}
    for r in csv.DictReader(open(HERE / "axes.csv", encoding="utf-8")):
        ticks.setdefault((r["figure"], r["panel"], r["axis"]), []).append((float(r["tick_pt"]), float(r["tick_label"])))
    maps = {}
    for k, v in ticks.items():
        b, a = np.polyfit([p for p, _ in v], [x for _, x in v], 1)    # value = a + b * pt
        maps[k] = (a, b)
    return maps


def render(page, clip):
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def to_pt(maps, fig, panel, ax, value):
    a, b = maps[(fig, panel, ax)]
    return (value - a) / b


def load():
    """Dots and bars with published and generated positions (pt)."""
    maps = axis_maps()
    comp = {(r["figure"], r["panel"], r["group"], r["dot"]): r for r in csv.DictReader(open(HERE / "compare.csv", encoding="utf-8"))}
    items = []
    for r in csv.DictReader(open(POINTS, encoding="utf-8")):
        c = comp[(r["figure"], r["panel"], r["group"], r["dot"])]
        ok = all(abs(float(c[f"{ax}_published"]) - float(c[f"{ax}_generated"])) <= TOL_PT * abs(maps[(r["figure"], r["panel"], ax)][1])
                 for ax in "xy")
        items.append({"fig": r["figure"], "panel": r["panel"], "group": r["group"], "kind": "dot", "ok": ok,
                      "x": float(r["x_pt"]), "y": float(r["y_pt"]),
                      "xg": to_pt(maps, r["figure"], r["panel"], "x", float(c["x_generated"])),
                      "yg": to_pt(maps, r["figure"], r["panel"], "y", float(c["y_generated"])),
                      "dev": max(abs(float(c[f"{ax}_published"]) - float(c[f"{ax}_generated"])) / abs(maps[(r["figure"], r["panel"], ax)][1]) for ax in "xy")})
    for r in csv.DictReader(open(HERE / "histogram.csv", encoding="utf-8")):
        c = comp[(r["figure"], r["panel"], r["group"], r["bar"])]
        xl, xr = (to_pt(maps, "Figure 5", "b", "x", float(r[k])) for k in ("x_left", "x_right"))
        xg = to_pt(maps, "Figure 5", "b", "x", float(c["x_generated"]))
        ok = all(abs(float(c[f"{ax}_published"]) - float(c[f"{ax}_generated"])) <= TOL_PT * abs(maps[("Figure 5", "b", ax)][1]) for ax in "xy")
        items.append({"fig": "Figure 5", "panel": "b", "group": r["group"], "kind": "bar", "ok": ok,
                      "x": (xl + xr) / 2, "y": to_pt(maps, "Figure 5", "b", "y", float(r["height"])),
                      "xg": xg + (xr - xl) / 2, "yg": to_pt(maps, "Figure 5", "b", "y", float(c["y_generated"])),
                      "dev": max(abs(float(c[f"{ax}_published"]) - float(c[f"{ax}_generated"])) / abs(maps[("Figure 5", "b", ax)][1]) for ax in "xy")})
    return items


def overlay(doc, key, spec, items):
    page = doc[spec["page"] - 1]
    clip = fitz.Rect(*spec["clip"])
    clip = fitz.Rect(clip.x0, clip.y0, min(clip.x1, page.rect.width), min(clip.y1, page.rect.height))
    img = render(page, clip)
    panels = {(i["fig"], i["panel"]) for i in items if i["fig"] == f"Figure {key}"}
    sel = [i for i in items if i["fig"] == f"Figure {key}"]
    good = [i for i in sel if i["ok"]]
    bad = [i for i in sel if not i["ok"]]
    w_in = 7.0 * min(clip.width / clip.height, 2.6) / 1.2 + 0.4
    w_in = max(5.5, min(w_in, 8.0))
    h_in = w_in * clip.height / clip.width + 0.9
    fig_, axes = plt.subplots(1, 2, figsize=(2 * w_in, h_in), dpi=140)
    for ax in axes:
        ax.imshow(img, extent=[clip.x0, clip.x1, clip.y1, clip.y0], interpolation="lanczos")
        ax.set_xlim(clip.x0, clip.x1)
        ax.set_ylim(clip.y1, clip.y0)
        ax.axis("off")
    n_dots = sum(1 for i in good if i["kind"] == "dot")
    n_all_dots = sum(1 for i in sel if i["kind"] == "dot")
    n_bars = sum(1 for i in good if i["kind"] == "bar")
    n_all_bars = sum(1 for i in sel if i["kind"] == "bar")
    count = f"{n_dots} of {n_all_dots} dots" + (f" and {n_bars} of {n_all_bars} histogram bars" if n_all_bars else "")
    axes[0].set_title(f"{spec['title']} as published", fontsize=10)
    axes[1].set_title(f"{spec['title']}: {count} reproduced by NumPy {spec['seed']}", fontsize=9)
    pt_per_pdf = w_in * 72 / clip.width            # display points per PDF point
    ring = (3.2 * pt_per_pdf) ** 2
    cross = (2.2 * pt_per_pdf) ** 2
    ax = axes[1]
    for rows, edge, lw in ((bad, "0.55", 0.6), (good, RED, 0.7)):
        if rows:
            ax.scatter([r["x"] for r in rows], [r["y"] for r in rows], s=ring, facecolors="none", edgecolors=edge, linewidths=lw)
    if good:
        ax.scatter([r["xg"] for r in good], [r["yg"] for r in good], s=cross, marker="+", color="black", linewidths=0.4)
    for (f, p, g), (text, (tx, ty)) in spec["labels"].items():
        grp = [r for r in good if (r["fig"], r["panel"], r["group"]) == (f, p, g)]
        if not grp:
            continue
        cx, cy = np.median([r["x"] for r in grp]), np.median([r["y"] for r in grp])
        ax.annotate(text, (cx, cy), xytext=(tx, ty), fontsize=6, color=RED, ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", color=RED, lw=0.4, alpha=0.7),
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=RED, lw=0.4, alpha=0.92))
    handles = [
        Line2D([], [], ls="", marker="o", mfc="none", mec=RED, label="published point, reproduced"),
        Line2D([], [], ls="", marker="+", color="black", label="generated value"),
        Line2D([], [], ls="", marker="o", mfc="none", mec="0.55", label=f"published point, not reproduced ({len(bad)})"),
    ]
    fig_.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
    dev = max(r["dev"] for r in sel)
    fig_.text(0.5, 0.075, f"largest |published - generated| in this figure: {dev:.4f} pt of the printed position", ha="center",
              fontsize=7.5, color="0.3")
    fig_.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.14, wspace=0.03)
    path = OUT / f"figure_{key}_overlay.png"
    fig_.savefig(path)
    plt.close(fig_)
    return path


def zoom(doc, items):
    """Close-up of the teal OPERA dots of Figure 1c, to show that the crosses sit on the dots."""
    page = doc[3]
    grp = [i for i in items if (i["fig"], i["panel"], i["group"]) == ("Figure 1", "c", "OPERA (diverse)") and i["ok"]][:600]
    sub = [g for g in grp if 440 <= g["x"] <= 480 and 205 <= g["y"] <= 245]
    clip = fitz.Rect(438, 203, 482, 247)
    img = render(page, clip)
    fz, axz = plt.subplots(figsize=(4.4, 4.4 * clip.height / clip.width + 0.6), dpi=200)
    axz.imshow(img, extent=[clip.x0, clip.x1, clip.y1, clip.y0], interpolation="lanczos")
    axz.scatter([g["x"] for g in sub], [g["y"] for g in sub], s=150, facecolors="none", edgecolors=RED, linewidths=0.8)
    axz.scatter([g["xg"] for g in sub], [g["yg"] for g in sub], s=90, marker="+", color="black", linewidths=0.8)
    axz.set_xlim(clip.x0, clip.x1)
    axz.set_ylim(clip.y1, clip.y0)
    axz.axis("off")
    axz.set_title("Figure 1c close-up, teal dots in a 44 x 44 pt window\nred ring = published dot, black + = generated value", fontsize=7)
    fz.tight_layout()
    path = OUT / "figure_1_zoom_opera_teal.png"
    fz.savefig(path)
    plt.close(fz)
    return path


def main():
    OUT.mkdir(exist_ok=True)
    doc = fitz.open(str(PDF))
    items = load()
    made = [overlay(doc, k, s, items) for k, s in FIGS.items()] + [zoom(doc, items)]
    print("wrote", [p.name for p in made])


if __name__ == "__main__":
    main()
