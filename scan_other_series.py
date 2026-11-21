"""Look for further seeded series in the article PDF beyond the figures in replay.py.

Takes every stroked polyline with at least 12 segments (curves) and the dot groups on pages 15-17,
and, for the x and y positions of each (raw, and for polylines also detrended by a degree-6
polynomial in the point index), correlates them with default_rng(seed) uniform and normal
streams (seeds 0-399; the stream, its even and its odd elements; every start position up to 3000).
A correlation above 0.9 (0.99 for fewer than 40 points) is reported. Needs PyMuPDF and NumPy; writes
screen/other_series_scan.txt. Takes about a minute.

Run:  python scan_other_series.py
"""
from pathlib import Path

import fitz
import numpy as np

HERE = Path(__file__).resolve().parent
doc = fitz.open(str(HERE / "sources" / "10.3390--polym18141733.pdf"))
V = {}
for pno in range(1, len(doc) + 1):
    page, k = doc[pno - 1], 0
    for d in page.get_drawings(extended=True):
        if d.get("type") in ("clip", "group"):
            continue
        r, ops = d["rect"], "".join(i[0] for i in d["items"])
        if d["type"] == "s" and len(d["items"]) >= 12 and set(ops) == {"l"} and r.width > 10:
            pts = [d["items"][0][1]] + [i[2] for i in d["items"]]
            for nm, v in (("x", np.array([q.x for q in pts])), ("y", np.array([q.y for q in pts]))):
                if np.std(v) > 0:
                    t = np.arange(len(v))
                    res = v - np.polyval(np.polyfit(t, v, min(6, len(v) - 3)), t)
                    if res.std() > 1e-3:
                        V[(pno, f"polyline {k}", nm, "detrended")] = res
                    V[(pno, f"polyline {k}", nm, "raw")] = v
            k += 1
for pno in (15, 16, 17):
    g = {}
    for d in doc[pno - 1].get_drawings(extended=True):
        if d.get("type") in ("clip", "group"):
            continue
        r = d["rect"]
        if d["type"] in ("fs", "f") and "".join(i[0] for i in d["items"]) == "cccccccc" and 1 < r.width < 4:
            g.setdefault((tuple(round(float(v), 2) for v in (d["fill"] or ())), round(r.width, 2)), []).append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
    for kk, s in g.items():
        s = np.array(s)
        V[(pno, f"dots {kk}", "x", "raw")] = s[:, 0]
        V[(pno, f"dots {kk}", "y", "raw")] = s[:, 1]
L, NFFT = 3000, 8192


def best(v, spec):
    """Largest |correlation| of v with any window of the stream (spec = (fft, cumsum, cumsum of squares))."""
    n = len(v)
    vz = (v - v.mean()) / v.std()
    f, cs, cs2 = spec
    m = (cs[n:] - cs[:-n]) / n
    sd = np.sqrt(np.maximum((cs2[n:] - cs2[:-n]) / n - m ** 2, 1e-18))
    cc = np.fft.irfft(f * np.fft.rfft(vz[::-1], NFFT), NFFT)[n - 1:len(cs) - 1] / n / sd
    k = int(np.argmax(np.abs(cc)))
    return abs(cc[k]), k


def prep(s):
    return np.fft.rfft(s, NFFT), np.cumsum(np.r_[0, s]), np.cumsum(np.r_[0, s ** 2])


hits = []
for seed in range(400):
    u = np.random.default_rng(seed).random(L)
    z = np.random.default_rng(seed).standard_normal(L)
    streams = {"uniform": prep(u), "uniform even": prep(u[0::2]), "uniform odd": prep(u[1::2]),
               "normal": prep(z), "normal even": prep(z[0::2]), "normal odd": prep(z[1::2])}
    for key, v in V.items():
        thr = 0.99 if len(v) < 40 else 0.9
        for nm, spec in streams.items():
            c, k = best(v, spec)
            if c > thr:
                hits.append((c, seed, nm, k, key, len(v)))
lines = [f"{len(V)} series tested (polylines with >= 12 segments on all pages; dot groups on pages 15-17), 400 seeds x 6 streams",
         f"{len(hits)} correlation(s) above the threshold (0.9 for >= 40 points, 0.99 for fewer)"]
for c, seed, nm, k, key, n in sorted(hits, reverse=True)[:15]:
    lines.append(f"  r = {c:.4f} seed {seed} {nm} start {k}: page {key[0]} {key[1]} {key[2]} ({key[3]}), {n} points")
big = [h for h in hits if h[5] >= 40]
lines.append(f"hits among series with at least 40 points: {len(big)}")
(HERE / "screen" / "other_series_scan.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
