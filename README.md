# NBA Historical Game Analysis — 80 Seasons (1946–2026)

PCA-based structure analysis, home-court advantage trends, and data-quality findings across **72,606 NBA games** spanning **1946-11-26 to 2026-01-21** — every season in league history, including the BAA years (1946–49) that preceded the NBA merger.

All data was self-collected through a rate-limited ingestion pipeline against the NBA CDN and Stats APIs, then cleaned and merged into one game-level dataset with 30 box-score features per game (team totals plus per-player aggregates for both sides).

**Interactive dashboards:** [Tableau Public — home-court decline, PCA scree plot, correlation matrix](https://public.tableau.com/app/profile/minchuan.wu/vizzes)

---

## Key Findings

### 1. Home-court advantage has been eroding for 70 years

| Decade | Games | Home Win Rate | Avg Margin (Home − Away) |
|--------|-------|---------------|--------------------------|
| 1940s | 175 | 61.7% | +3.65 |
| 1950s | 2,727 | **73.1%** | +5.63 |
| 1960s | 4,320 | 65.7% | +4.30 |
| 1970s | 8,144 | 64.5% | +4.23 |
| 1980s | 10,026 | 64.8% | +4.54 |
| 1990s | 11,697 | 61.6% | +3.75 |
| 2000s | 13,553 | 60.7% | +3.37 |
| 2010s | 13,746 | 58.9% | +2.79 |
| 2020s | 8,159 | **55.2%** | +1.96 |

The home team's edge has fallen from nearly 3-in-4 wins in the 1950s to barely better than a coin flip today — a decline of ~18 percentage points, with the average home margin shrinking from +5.6 to +2.0 points. The all-time aggregate (61.6%) substantially overstates the advantage a home team enjoys in the modern game.

### 2. Game structure is low-dimensional

Standardized PCA over the 30 box-score features:

- **9 components explain 80.8%** of variance; 14 components reach 90%.
- **PC1 (34.9%) — "game efficiency factor."** Top loadings: home/away field-goal percentage (+0.287 / +0.285), rebounds (+0.279 both sides), assists (+0.275). High-PC1 games are efficient, high-quality games on both ends.
- **PC2 (12.2%) — "scoring concentration."** Dominated by per-player scoring aggregates (`player_pts_sum`, `player_pts_std`, `player_pts_max`): games where individual stars carried the load.
- The PC1–PC2 scatter separates games into **three distinct clusters that correspond to statistical-tracking eras**, not basketball styles: steals, blocks, and turnovers were only recorded from 1973-74, and the three-point line arrived in 1979-80. Earlier games carry structural zeros for those features. This is a property of how league record-keeping evolved — and a reminder that "clusters" in a PCA plot deserve a mechanism check before interpretation.

### 3. Feature redundancy is substantial

Eight feature pairs exceed |r| ≥ 0.9:

| Pair | r |
|------|---|
| home_player_pm_avg ↔ away_player_pm_avg | −0.997 |
| home_fieldGoalsPercentage ↔ away_fieldGoalsPercentage | 0.937 |
| home_assists ↔ home_fieldGoalsPercentage | 0.921 |
| away_assists ↔ away_fieldGoalsPercentage | 0.914 |
| home_reboundsTotal ↔ away_reboundsTotal | 0.911 |
| home_turnovers ↔ away_steals | 0.906 |
| away_player_pts_max ↔ away_player_pts_std | 0.904 |
| home_steals ↔ away_turnovers | 0.903 |

Some are mechanical identities (plus-minus averages are zero-sum between opponents; one team's turnovers are largely the other's steals). For modeling, dropping one member of each pair — starting with `away_player_pm_avg` — reduces multicollinearity with negligible information loss.

Weighted feature importance (|loading| × explained variance, summed over the nine components reaching 80%) ranks **assists and field-goal percentage** at the top for both sides, followed by turnovers and per-player scoring aggregates. Full ranking in `data/pca_feature_importance.csv`.

---

## A Methodological Note: Catching Target Leakage

An earlier iteration of this analysis fit a sigmoid win-probability curve, `P(home win) = 1 / (1 + e^(−k·margin))` with k = 0.155, and evaluated it against game outcomes — producing a "prediction accuracy" of 99.74%.

That number was the red flag, not the result. The model was being fed the **final score differential**, which *is* the outcome: whoever finishes ahead has won, by definition. The evaluation was circular. The residual 0.26% traced back to label/margin inconsistencies in the source data, not to model error.

Two changes followed:

1. **Reframing.** Analyses built on final box-score statistics are treated here as **post-hoc attribution** (which game characteristics co-occur with winning), not prediction. The sigmoid curve remains useful as an *in-game* heuristic applied to the live score margin with a time-adjusted k — a separate problem with a separate evaluation design.
2. **A leakage check as standard practice.** Any suspiciously strong metric now triggers the same question first: does any input encode the target?

## Data Quality Notes

Quality gates are codified as a **Great Expectations** suite (`gx_quality_checks.py`): 15 expectations covering completeness, uniqueness, domain membership, value ranges, and label consistency. Four of them fail by design — they are the detectors for the issues below. Running the suite is what surfaced problems 2 and 3, which manual inspection had missed.

**1. Zero final margin — 58 rows (0.08%).** The NBA has no ties. Inspection shows two failure modes: unplayed or cancelled fixtures recorded as 0–0 with all-zero shooting lines, and preseason games carrying box-score stats but missing final scores. Excluded from win-rate calculations.

**2. Label/margin sign conflict — 191 rows (0.26%).** The `home_win_target` label disagrees with the sign of the final margin on 191 rows, giving a 99.74% consistency rate. Only 33 of those are zero-margin rows; the remaining **158 have a nonzero margin whose sign contradicts the label** (e.g. a 2004 game recorded at +3 for the home team but labelled a loss). They cluster in the 1970s–80s (135 of 158) and taper off after 1990, consistent with a historical record-keeping or home/away attribution problem rather than a parsing bug in this pipeline. Any modelling on the affected seasons should treat the label as suspect.

**3. Field-goal percentage outside [0, 1] — 4 rows.** All from the 1960s, with values up to 5.125, indicating a unit or parsing error in the source rather than a real shooting percentage.

**4. Era-dependent zero-fill.** Steals, blocks, and turnovers exist only from 1973-74; three-point fields only from 1979-80. Values before those seasons are structural zeros, which shapes the PCA geometry (see finding 2) and should be handled explicitly (era dummies, era-restricted subsets, or masking) in any downstream modelling.

In total **220 rows (0.30%)** fail at least one gate. The headline findings above are computed with the zero-margin rows excluded; the label-conflict rows are flagged rather than dropped, since removing them would silently discard real games.

## Repository Layout

```
├── README.md
├── analysis.py                          # regenerates every number and CSV in this report
├── gx_quality_checks.py                 # Great Expectations suite (15 expectations)
├── data/
│   ├── home_win_rate_by_decade.csv
│   ├── pca_variance_explained.csv
│   ├── pca_feature_importance.csv
│   └── correlation_matrix_top15_long.csv
└── assets/
    └── pca_sigmoid_analysis.png         # original visualization dashboard
```

## Reproduce

```bash
pip install pandas numpy scikit-learn great_expectations
python analysis.py --input nba_combined_ml_data_with_sigmoid.csv --out-dir data
python gx_quality_checks.py --input nba_combined_ml_data_with_sigmoid.csv
```

The source dataset (72,606 games × 39 columns) is derived from publicly available NBA statistics via a self-built, rate-limited collection pipeline (per-request delays and batch cool-downs against the NBA CDN and Stats APIs).

---

*Analysis: Minchuan (Kevin) Wu · Data coverage: 1946–2026, 80 seasons, 72,606 games*
