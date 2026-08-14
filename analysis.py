"""
Regenerates every number and CSV in README.md from the source dataset.

Usage:
    python analysis.py --input nba_combined_ml_data_with_sigmoid.csv --out-dir data
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

NON_FEATURES = [
    "gameId", "gameDateTimeEst", "home_win_target", "home_teamId", "home_teamName",
    "away_teamId", "away_teamName", "score_diff", "home_win_prob_sigmoid",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out-dir", default="data")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.input, encoding="utf-8-sig")
    df["year"] = pd.to_datetime(df["gameDateTimeEst"], errors="coerce").dt.year
    feats = [c for c in df.columns if c not in NON_FEATURES + ["year"]]
    print(f"{len(df):,} games | {df['year'].min():.0f}-{df['year'].max():.0f} | {len(feats)} features")

    # --- Data-quality flag: zero final margin (NBA has no ties) ---
    anomalies = df[df["score_diff"] == 0]
    print(f"Flagged {len(anomalies)} zero-differential rows ({len(anomalies)/len(df):.2%})")
    clean = df[df["score_diff"] != 0]

    # --- 1. Home win rate by decade (anomalies excluded) ---
    dec = (clean["year"] // 10 * 10).astype("Int64")
    tab = (
        clean.groupby(dec)
        .agg(games=("home_win_target", "size"),
             home_win_rate=("home_win_target", "mean"),
             avg_score_diff=("score_diff", "mean"))
        .reset_index()
    )
    tab.columns = ["decade", "games", "home_win_rate", "avg_score_diff"]
    tab["decade"] = tab["decade"].astype(int).astype(str) + "s"
    tab["home_win_rate_pct"] = (tab["home_win_rate"] * 100).round(2)
    tab["avg_score_diff"] = tab["avg_score_diff"].round(2)
    tab[["decade", "games", "home_win_rate_pct", "avg_score_diff"]].to_csv(
        os.path.join(args.out_dir, "home_win_rate_by_decade.csv"), index=False
    )
    print(tab[["decade", "games", "home_win_rate_pct"]].to_string(index=False))

    # --- 2. PCA (standardized, all games, all features) ---
    X = StandardScaler().fit_transform(df[feats].values)
    p = PCA().fit(X)
    vr = p.explained_variance_ratio_
    k80 = int(np.searchsorted(np.cumsum(vr), 0.80)) + 1
    print(f"PC1 {vr[0]:.2%} | {k80} components reach 80% ({np.cumsum(vr)[k80-1]:.2%})")
    pd.DataFrame({
        "component": range(1, len(vr) + 1),
        "variance_pct": (vr * 100).round(2),
        "cumulative_pct": (np.cumsum(vr) * 100).round(2),
    }).to_csv(os.path.join(args.out_dir, "pca_variance_explained.csv"), index=False)

    # --- 3. Weighted feature importance over components reaching 80% ---
    imp = (np.abs(p.components_[:k80]) * vr[:k80, None]).sum(axis=0)
    rank = pd.Series(imp, index=feats).sort_values(ascending=False).round(4)
    rank.rename("weighted_importance").to_csv(
        os.path.join(args.out_dir, "pca_feature_importance.csv")
    )

    # --- 4. Correlation matrix, top-15 features, long format for Tableau ---
    corr = pd.DataFrame(np.corrcoef(X, rowvar=False), index=feats, columns=feats)
    top15 = list(rank.head(15).index)
    long = (
        corr.loc[top15, top15]
        .reset_index()
        .melt(id_vars="index", var_name="feature_b", value_name="correlation")
        .rename(columns={"index": "feature_a"})
    )
    long["correlation"] = long["correlation"].round(3)
    long.to_csv(os.path.join(args.out_dir, "correlation_matrix_top15_long.csv"), index=False)

    hi = [
        (a, b, round(corr.loc[a, b], 3))
        for i, a in enumerate(feats)
        for b in feats[i + 1:]
        if abs(corr.loc[a, b]) >= 0.9
    ]
    print("Pairs with |r| >= 0.9:")
    for a, b, r in sorted(hi, key=lambda t: -abs(t[2])):
        print(f"  {a} <-> {b}: {r}")


if __name__ == "__main__":
    main()
