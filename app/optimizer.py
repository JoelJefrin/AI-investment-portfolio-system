import numpy as np
import pandas as pd

from app.risk_analysis import risk_capacity_limits


def optimize_portfolio(
    assets: pd.DataFrame,
    risk_label: str,
    simulations: int = 8000,
    risk_free_rate: float = 0.03,
) -> tuple[pd.DataFrame, dict[str, float]]:
    rng = np.random.default_rng(11)
    expected_returns = assets["expected_return"].to_numpy()
    volatility = assets["volatility"].to_numpy()
    corr = _build_correlation_matrix(assets)
    covariance = np.outer(volatility, volatility) * corr
    limits = risk_capacity_limits(risk_label)

    best_score = -np.inf
    best_weights = None
    best_metrics = {}

    for _ in range(simulations):
        weights = rng.dirichlet(np.ones(len(assets)))
        weights = _apply_constraints(weights, assets, limits)
        portfolio_return = float(weights @ expected_returns)
        portfolio_volatility = float(np.sqrt(weights.T @ covariance @ weights))
        sharpe = (portfolio_return - risk_free_rate) / portfolio_volatility if portfolio_volatility else 0.0
        diversification = 1 - float(np.sum(weights**2))
        penalty = _risk_penalty(portfolio_volatility, risk_label)
        score = sharpe + diversification * 0.35 - penalty

        if score > best_score:
            best_score = score
            best_weights = weights
            best_metrics = {
                "expected_return": portfolio_return,
                "volatility": portfolio_volatility,
                "sharpe_ratio": sharpe,
                "diversification_score": diversification,
            }

    portfolio = assets.copy()
    portfolio["allocation"] = best_weights
    portfolio = portfolio[portfolio["allocation"] >= 0.01].copy()
    portfolio["allocation"] = portfolio["allocation"] / portfolio["allocation"].sum()
    best_metrics = recalculate_metrics(portfolio, risk_free_rate)
    return portfolio.sort_values("allocation", ascending=False), best_metrics


def recalculate_metrics(portfolio: pd.DataFrame, risk_free_rate: float = 0.03) -> dict[str, float]:
    weights = portfolio["allocation"].to_numpy()
    returns = portfolio["expected_return"].to_numpy()
    volatility = portfolio["volatility"].to_numpy()
    corr = _build_correlation_matrix(portfolio)
    covariance = np.outer(volatility, volatility) * corr
    portfolio_return = float(weights @ returns)
    portfolio_volatility = float(np.sqrt(weights.T @ covariance @ weights))
    sharpe = (portfolio_return - risk_free_rate) / portfolio_volatility if portfolio_volatility else 0.0
    diversification = 1 - float(np.sum(weights**2))
    return {
        "expected_return": portfolio_return,
        "volatility": portfolio_volatility,
        "sharpe_ratio": sharpe,
        "diversification_score": diversification,
    }


def _build_correlation_matrix(assets: pd.DataFrame) -> np.ndarray:
    n_assets = len(assets)
    corr = np.full((n_assets, n_assets), 0.25)
    np.fill_diagonal(corr, 1.0)

    sectors = assets["sector"].tolist()
    for i in range(n_assets):
        for j in range(n_assets):
            if i != j and sectors[i] == sectors[j]:
                corr[i, j] = 0.65
            if "Bonds" in {sectors[i], sectors[j]} or "Gold" in {sectors[i], sectors[j]}:
                corr[i, j] = min(corr[i, j], 0.10)
            if "Cash" in {sectors[i], sectors[j]}:
                corr[i, j] = 0.02

    return corr


def _apply_constraints(weights: np.ndarray, assets: pd.DataFrame, limits: dict[str, float]) -> np.ndarray:
    weights = np.minimum(weights, limits["max_single_asset"])

    high_risk_mask = assets["risk_bucket"].eq("High").to_numpy()
    high_risk_total = weights[high_risk_mask].sum()
    if high_risk_total > limits["max_high_risk"]:
        weights[high_risk_mask] *= limits["max_high_risk"] / high_risk_total

    defensive_mask = assets["sector"].isin(["Bonds", "Gold", "Cash"]).to_numpy()
    defensive_total = weights[defensive_mask].sum()
    if defensive_total < limits["min_defensive"] and defensive_mask.any():
        shortfall = limits["min_defensive"] - defensive_total
        weights[defensive_mask] += shortfall / defensive_mask.sum()

    return weights / weights.sum()


def _risk_penalty(volatility: float, risk_label: str) -> float:
    target = {"Low": 0.11, "Medium": 0.18, "High": 0.28}[risk_label]
    return max(0.0, volatility - target) * 2.0
