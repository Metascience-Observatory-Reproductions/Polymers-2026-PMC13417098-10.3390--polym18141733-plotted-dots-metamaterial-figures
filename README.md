# Reproducing data in "OPERA: A Unified Framework for AI-Assisted Polymer Metamaterial Design Through Operator Learning, Physics Embedding, and Normalizing-Flow Inverse Architecture" with a random number generator

**Summary**
- The points plotted in six scatter and histogram panels (Figures 1c, 2f, 4d-f, 5a-b and 7e), 3,440 dots and 60 histogram bars, equal the output of NumPy's `default_rng` with seeds 11, 21, 3, 8 and 3. `replay.py` reproduces 6,580 values, every dot position and bar height within 0.01 pt of its position in the article PDF (the largest difference is 0.0016 pt), plus 420 evenly spaced x values.
- The recipes are simple: uniform and normal draws, a normal noise term added to a line (y = x + noise), and a ratio y = 1 + x * uniform(1, 6). The seeds and stream positions run in order with no gaps.
- The captions describe these points as FEH-computed (finite element homogenization) results and surrogate-model predictions ("each point is an FEH-computed pair"). The paper does not say that they were simulated, drawn at random or illustrative.
- The screen reported Figures 1c, 2f and 7e; Figures 4 and 5 were found while checking the other figures. The replay kit's own tolerance (about 3e-8 pt, float32 rounding of a PDF coordinate) is far finer than the stored dot positions, so it counted only 1 of 2,613 values.

## Paper

Koffi Enakoutsa and Ivan Giorgio, "OPERA: A Unified Framework for AI-Assisted Polymer Metamaterial Design Through Operator Learning, Physics Embedding, and Normalizing-Flow Inverse Architecture", *Polymers* 2026, 18(14), 1733. DOI: [10.3390/polym18141733](https://doi.org/10.3390/polym18141733). Europe PMC: [PMC13417098](https://europepmc.org/article/PMC/PMC13417098). Open access (CC BY 4.0).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

The values are the positions of dots (vector circles) and histogram bars drawn in the article PDF. `extract_figure_points.py` reads them from `sources/10.3390--polym18141733.pdf` and converts them to axis units with each panel's tick marks (`axes.csv`); the points are in `Polymers-2026-PMC13417098-10.3390--polym18141733-plotted-dots-metamaterial-figures.csv`, the bars in `histogram.csv`. What the paper says they are:
- Figure 1 caption: "Property-space coverage: each point is an FEH-computed pair" of the two normalized effective moduli, "the reproduced original dataset (grey) concentrates near isotropy, whereas the present dataset (teal) covers strongly anisotropic configurations."
- Figure 2 caption: "Parity for C12eff (predicted vs. FEH reference, normalized)", with R2 = 0.912 and Ntest = 2000. Figure 4 caption: parity "(FEH-achieved vs. target)", R2 > 0.92, N = 180.
- Figure 5 caption: "PCA of the property space" (a) and "Density histogram" (b); Section 5 says the panels "show that the present dataset fills the property space and covers the full density range". Figure 7 caption: "Achievable anisotropy vs. density (FEH)."
- Methods ("Dataset generation"): "Effective properties were computed by finite element homogenization (bilinear 4-node elements, plane stress, 32 × 32 mesh, periodic boundary conditions)."
- Data availability: the data are "available from the corresponding author on reasonable request".

The only mentions of randomness in the text are "randomly initialized inverse decoders" and random sampling as an active-learning baseline.

## Finding

The complete generating program (NumPy, one `default_rng(seed)` per figure):

```python
import numpy as np

# Figure 1c: property-space coverage (seed 11)
rng = np.random.default_rng(11)
grey_x = np.minimum(rng.normal(0.85, 0.12, 400), 1.25)           # "Original (biased)"
grey_y = np.minimum(grey_x + rng.normal(0.0, 0.07, 400), 1.25)
teal_x = rng.uniform(0.05, 1.2, 600)                             # "OPERA (diverse)"
teal_y = rng.uniform(0.05, 1.2, 600)

# Figure 2f: parity plot of C12, R2 = 0.912 (seed 21)
rng = np.random.default_rng(21)
ref = rng.uniform(-0.35, 0.45, 220)                              # x axis, "Reference"
sd = np.sqrt(np.var(ref) * (1 - 0.912) / 0.912)
pred = ref + rng.normal(0.0, sd, 220)                            # y axis, "Predicted"

# Figure 4d-f: inverse-design parity (seed 3); target on an even grid
rng = np.random.default_rng(3)
target = np.linspace(0.2, 1.0, 140)
achieved_d = target + rng.normal(0.0, 0.02, 140)
achieved_e = target + rng.normal(0.0, 0.05, 140)
achieved_f = target + rng.normal(0.0, 0.025, 140)

# Figure 5a-b: dataset diversity (seed 8), one stream in this order
rng = np.random.default_rng(8)
pc_original = rng.normal(0.0, 0.35, (400, 2))                    # columns PC1, PC2
pc_opera = rng.uniform(-1.6, 1.6, (600, 2))
rho_original = np.minimum(rng.normal(0.90, 0.06, 4000), 1.0)
rho_opera = rng.uniform(0.10, 0.95, 4000)
pdf_original, edges_original = np.histogram(rho_original, bins=30, density=True)
pdf_opera, edges_opera = np.histogram(rho_opera, bins=30, density=True)

# Figure 7e: achievable anisotropy vs density (seed 3)
rng = np.random.default_rng(3)
density = rng.uniform(0.2, 0.9, 800)
ratio = 1.0 + density * rng.uniform(1.0, 6.0, 800)

print(len(grey_x) + len(teal_x) + len(ref) + 3 * len(target) + len(pc_original) + len(pc_opera) + len(density), "plotted points generated")
```

- **Ranges and distributions.** Figure 1c: grey x ~ normal(0.85, 0.12) clipped at 1.25, grey y = x + normal(0, 0.07) clipped at 1.25; teal x and y ~ uniform(0.05, 1.2), independent. Figure 2f: x ~ uniform(-0.35, 0.45), y = x + normal(0, sd) with sd = sqrt(var(x) (1 - 0.912) / 0.912) = 0.07247, the noise level that targets the printed R2. Figure 4: x = np.linspace(0.2, 1, 140) (not a random draw), y = x + normal(0, 0.02 / 0.05 / 0.025) in panels d / e / f. Figure 5a: grey normal(0, 0.35) in both PC1 and PC2, teal uniform(-1.6, 1.6); Figure 5b: 4,000 values each, grey normal(0.90, 0.06) capped at 1, teal uniform(0.10, 0.95), histogram bins = 30 between the sample minimum and maximum. Figure 7e: x ~ uniform(0.2, 0.9), y = 1 + x * uniform(1, 6).
- **Stream positions.** Seed 11: normal draws 0-399 (grey x) and 400-799 (grey noise), then uniform stream positions 819-1418 (teal x) and 1419-2018 (teal y). Seed 21: uniform 0-219, then 220 normal draws. Seed 3 (Figure 4): normal draws 0-139, 140-279, 280-419. Seed 8: normal draws 0-799, uniform positions 812-2011, then 4,000 normal and 4,000 uniform draws. Seed 3 (Figure 7e): uniform 0-799 (density) and 800-1599 (the multiplier).
- **Derived values.** Every y adds noise to, or multiplies, the unrounded x.

Run `python replay.py`; it prints a line per axis of each group and ends with:

`6580 of 6580 claimed values reproduced (every dot x and y, and the left edge and height of every drawn histogram bar, within 0.01 pt of its position in the PDF).`

## Published vs generated values

Values are in axis units. "Published" is the value read off the PDF; "generated" is the NumPy output (full precision in `compare.csv`, with the difference).

<table>
<tr><th rowspan="2">panel, group</th><th rowspan="2">dot / bar</th><th colspan="2">x (Fig. 5b: bar left edge)</th><th colspan="2">y (Fig. 5b: density)</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>Fig. 1c Original (biased)</td><td>1</td><td>0.8541</td><td>0.8541</td><td>0.8802</td><td>0.8802</td></tr>
<tr><td>Fig. 1c Original (biased)</td><td>2</td><td>1.0132</td><td>1.0132</td><td>0.9606</td><td>0.9606</td></tr>
<tr><td>Fig. 1c Original (biased)</td><td>400</td><td>0.9020</td><td>0.9020</td><td>0.8052</td><td>0.8052</td></tr>
<tr><td>Fig. 1c OPERA (diverse)</td><td>1</td><td>0.1631</td><td>0.1631</td><td>0.0607</td><td>0.0607</td></tr>
<tr><td>Fig. 1c OPERA (diverse)</td><td>2</td><td>0.7361</td><td>0.7361</td><td>0.1431</td><td>0.1431</td></tr>
<tr><td>Fig. 1c OPERA (diverse)</td><td>600</td><td>1.0874</td><td>1.0874</td><td>0.8352</td><td>0.8352</td></tr>
<tr><td>Fig. 2f parity</td><td>1</td><td>0.2749</td><td>0.2749</td><td>0.3155</td><td>0.3155</td></tr>
<tr><td>Fig. 2f parity</td><td>2</td><td>0.1347</td><td>0.1347</td><td>0.1354</td><td>0.1354</td></tr>
<tr><td>Fig. 2f parity</td><td>220</td><td>0.2471</td><td>0.2471</td><td>0.2256</td><td>0.2256</td></tr>
<tr><td>Fig. 4e nueff</td><td>1</td><td>0.2000</td><td>0.2000</td><td>0.1535</td><td>0.1535</td></tr>
<tr><td>Fig. 4e nueff</td><td>2</td><td>0.2058</td><td>0.2058</td><td>0.2298</td><td>0.2298</td></tr>
<tr><td>Fig. 4e nueff</td><td>140</td><td>1.0000</td><td>1.0000</td><td>0.9954</td><td>0.9954</td></tr>
<tr><td>Fig. 5a Original dataset</td><td>1</td><td>-0.6084</td><td>-0.6084</td><td>-0.4678</td><td>-0.4678</td></tr>
<tr><td>Fig. 5a Original dataset</td><td>2</td><td>-0.4764</td><td>-0.4764</td><td>-0.1231</td><td>-0.1231</td></tr>
<tr><td>Fig. 5a OPERA dataset</td><td>1</td><td>-0.1558</td><td>-0.1558</td><td>0.5117</td><td>0.5117</td></tr>
<tr><td>Fig. 5a OPERA dataset</td><td>2</td><td>-0.1407</td><td>-0.1407</td><td>1.2518</td><td>1.2518</td></tr>
<tr><td>Fig. 5b OPERA</td><td>1</td><td>0.1002</td><td>0.1002</td><td>1.1036</td><td>1.1036</td></tr>
<tr><td>Fig. 5b OPERA</td><td>2</td><td>0.1285</td><td>0.1285</td><td>1.1213</td><td>1.1213</td></tr>
<tr><td>Fig. 7e OPERA</td><td>1</td><td>0.2600</td><td>0.2600</td><td>1.4664</td><td>1.4664</td></tr>
<tr><td>Fig. 7e OPERA</td><td>2</td><td>0.3658</td><td>0.3658</td><td>2.3349</td><td>2.3349</td></tr>
<tr><td>Fig. 7e OPERA</td><td>800</td><td>0.4668</td><td>0.4668</td><td>2.1562</td><td>2.1563</td></tr>
</table>

## Figure overlays

Red ring: published point or bar top that the generator reproduces; black `+`: the generated value; grey ring: published point not reproduced (none among the extracted points). Labels give the draws and constants.

![Figure 1: 1000 of 1000 points reproduced](overlays/figure_1_overlay.png)

Figure 1 of Enakoutsa et al. 2026 (CC BY 4.0), with markers added.

![Figure 1 close-up of the teal dots](overlays/figure_1_zoom_opera_teal.png)

Figure 1 of Enakoutsa et al. 2026 (CC BY 4.0), with markers added.

![Figure 2: 220 of 220 points reproduced](overlays/figure_2_overlay.png)

Figure 2 of Enakoutsa et al. 2026 (CC BY 4.0), with markers added.

![Figure 4: 420 of 420 points reproduced](overlays/figure_4_overlay.png)

Figure 4 of Enakoutsa et al. 2026 (CC BY 4.0), with markers added.

![Figure 5: 1000 of 1000 points and 60 of 60 bars reproduced](overlays/figure_5_overlay.png)

Figure 5 of Enakoutsa et al. 2026 (CC BY 4.0), with markers added.

![Figure 7: 800 of 800 points reproduced](overlays/figure_7_overlay.png)

Figure 7 of Enakoutsa et al. 2026 (CC BY 4.0), with markers added.

## Supporting observations (`python checks.py`)

1. **Match size.** The largest difference between a published and a generated value is 0.0016 pt (Figure 4e).
2. **Other seeds do not fit.** With the same recipe, seeds 0-199 give at most 2 of 600, 220, 600 and 800 dots within 0.01 pt (seeds 11, 21, 8, 3 give all of them).
3. **Printed R2 vs the plotted points** (R2 = 1 - SSE/SST of y about x): Figure 2f prints 0.912, the points give 0.9192; Figure 4d-f print 0.993, 0.925, 0.981 and the points give 0.9918, 0.9621, 0.9881.
4. **Counts.** Figure 2f has 220 dots, the caption says Ntest = 2000; Figure 4 has 140 dots per panel, the caption says N = 180.
5. **Figure 1c above the base modulus.** The caption normalizes by the base-polymer modulus E0. Of the 600 teal points, 173 have Ex > 1 or Ey > 1 (maximum 1.198); of the 400 grey points, 72 do (3 values sit at exactly 1.25, the clip). Teal x and y are uncorrelated (r = 0.023).
6. **Figure 5a.** The 1,000 points have var(PC1) = 0.512, var(PC2) = 0.537 and r = 0.039. Scores of a principal-component fit to these points would be uncorrelated with the first component the larger.
7. **Figure 5b.** The bar heights imply integer counts for N = 4,000 in both histograms (largest deviation 0.020 counts).
8. **Figure 7e.** y ranges from 1.232 to 6.030; 49 of 800 points lie above the "Target ratio=5" line, and y >= 1 + x for all points.
9. **Stream bookkeeping.** 800 normal draws use 819 64-bit words and 400 x 2 normal draws use 812, which are the starts of the uniform runs.

## Not explained

- Grey points of Figure 1c: the lower clip bound is not identifiable (no value near the low end), and whether y is clipped before or after adding noise cannot be told apart.
- Printed R2 values differ from the R2 of the plotted points (observation 3), and the printed counts differ from the number of points drawn (observation 4).
- The x values of Figure 4 equal `np.linspace(0.2, 1, 140)`; this is a regular grid, not a random draw, and is not counted as reproduced.
- Other series of the paper (curves, density estimates, the colour scale of Figure 7e, other panels) were not reproduced: `python scan_other_series.py` correlated 86 stroked series and dot groups with seeds 0-399 and found no match for any series of 40 or more points (`screen/other_series_scan.txt`). Filled shapes such as the density curves of Figure 2d were not tested.
- Possible explanations, stated neutrally: placeholder or illustrative data in the plotting code that the captions do not mention, or a process we do not know.

## Open checks

- No earlier version (preprint, thesis, conference paper) of this work was searched for or compared.
- The code and data are promised after acceptance or on request; they would show whether Figures 1c, 2f, 4, 5 and 7e were drawn from model output.

## Technical notes

NumPy's `default_rng` uses PCG64. A normal draw (ziggurat) uses one 64-bit word and occasionally more, so the uniform run after 800 normals starts at word 819, not 800 (observation 9). The histogram edges run from the sample minimum to the sample maximum; all 60 bars here are non-empty. The tolerance of 0.01 pt is far above the extraction noise (about 0.001 pt), and observation 2 shows other seeds do not come close.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access PDF figure screen, 2026-11-20).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- The repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13417098.1/PMC13417098.1.pdf [page 13], x 'p13-fam1' | `rng = np.random.default_rng(3)`, then `304.9239398742876 + 67.65837991315843 * rng.random(800)` | — | 0–799 | 0 of 799 |
| F2B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13417098.1/PMC13417098.1.pdf [page 4], x 'p4-fam0' | `rng = np.random.default_rng(11)`, then `386.89714757168633 + 112.53581639353624 * rng.random(1419)` | — | 819–1418 | 0 of 599 |
| F2B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13417098.1/PMC13417098.1.pdf [page 4], y 'p4-fam0' | `rng = np.random.default_rng(11)`, then `269.9294412171224 + -84.24004891532047 * rng.random(2019)` | — | 1419–2018 | 0 of 599 |
| F2B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13417098.1/PMC13417098.1.pdf [page 4], x 'p4-fam0' | `rng = np.random.default_rng(11)`, then `rng.normal(465.1826741529356, 11.742858299766723, 400)` | — | 0–399 | 1 of 398 |
| F3B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13417098.1/PMC13417098.1.pdf [page 6], x 'p6-fam0' | `rng = np.random.default_rng(21)`, then `441.9242805267373 + 78.75268294667893 * rng.random(220)` | — | 0–219 | 0 of 218 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `Polymers-2026-PMC13417098-10.3390--polym18141733-plotted-dots-metamaterial-figures.csv` | dot positions read from the PDF (pt) and in axis units |
| `histogram.csv`, `axes.csv` | bars of Figure 5b; tick marks |
| `extract_figure_points.py` | reads the dots, bars and ticks from `sources/10.3390--polym18141733.pdf` |
| `replay.py` | regenerates every value with NumPy, writes `compare.csv`, exits non-zero on a mismatch |
| `compare.csv` | published, generated and difference for each dot and bar |
| `checks.py` | the supporting observations above |
| `scan_other_series.py`, `screen/` | search of other series for seeded streams |
| `make_overlays.py`, `overlays/` | overlay figures |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python extract_figure_points.py   # needs sources/10.3390--polym18141733.pdf
python replay.py
python checks.py
python make_overlays.py
python scan_other_series.py
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Funding). "This research received no external funding."
