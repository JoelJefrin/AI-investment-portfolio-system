import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = ["expected_return", "volatility", "beta", "sharpe_ratio", "dividend_yield"]


def cluster_assets(assets: pd.DataFrame, n_clusters: int = 4) -> pd.DataFrame:
    clustered = assets.copy()
    scaler = StandardScaler()
    features = scaler.fit_transform(clustered[FEATURE_COLUMNS])
    model = KMeans(n_clusters=n_clusters, random_state=7, n_init=20)
    clustered["cluster"] = model.fit_predict(features)
    clustered["cluster_theme"] = clustered.groupby("cluster")["volatility"].transform(_theme_cluster)
    return clustered


def _theme_cluster(volatility: pd.Series) -> str:
    avg = volatility.mean()
    if avg < 0.10:
        return "Defensive"
    if avg < 0.20:
        return "Stable"
    if avg < 0.29:
        return "Balanced"
    return "Growth"


def recommend_assets(
    assets: pd.DataFrame,
    risk_label: str,
    preferred_sectors: list[str],
    max_assets: int = 8,
) -> pd.DataFrame:
    candidates = assets.copy()
    sector_match = candidates["sector"].isin(preferred_sectors)
    broad_assets = candidates["sector"].isin(["Broad Market", "Bonds", "Gold", "Cash"])
    candidates = candidates[sector_match | broad_assets]

    if risk_label == "Low":
        candidates = candidates[candidates["risk_bucket"].isin(["Low", "Medium"])]
        candidates["fit_score"] = (
            candidates["sharpe_ratio"] * 2.0
            + (1 - candidates["volatility"]) * 1.5
            + candidates["dividend_yield"]
            + broad_assets.loc[candidates.index].astype(int) * 0.4
        )
    elif risk_label == "Medium":
        candidates = candidates[candidates["risk_bucket"].isin(["Low", "Medium", "High"])]
        candidates["fit_score"] = (
            candidates["sharpe_ratio"] * 1.6
            + candidates["expected_return"] * 2.0
            - candidates["volatility"] * 0.5
            + sector_match.loc[candidates.index].astype(int) * 0.5
        )
    else:
        candidates = candidates[candidates["risk_bucket"].isin(["Medium", "High", "Low"])]
        candidates["fit_score"] = (
            candidates["expected_return"] * 3.0
            + candidates["sharpe_ratio"]
            + sector_match.loc[candidates.index].astype(int) * 0.7
            - candidates["volatility"] * 0.2
        )

    required_symbols = ["VTI", "VOO", "BND", "GLD", "CASH"]
    selected = candidates.sort_values("fit_score", ascending=False).head(max_assets)
    required = assets[assets["symbol"].isin(required_symbols)]
    selected = pd.concat([selected, required]).drop_duplicates("symbol")
    return selected.sort_values("fit_score", ascending=False, na_position="last").head(max_assets)


def explain_recommendation(risk_label: str, sectors: list[str], portfolio: pd.DataFrame) -> str:
    sector_text = ", ".join(sectors)
    top_assets = ", ".join(portfolio.head(3)["symbol"].tolist())
    return (
        f"This portfolio is tuned for a {risk_label.lower()} risk profile, emphasizes {sector_text}, "
        f"and anchors the allocation with diversified assets. The strongest matches are {top_assets}, "
        "while bonds, gold, or cash are included where useful to control volatility."
    )
