from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSET_UNIVERSE_PATH = PROJECT_ROOT / "data" / "asset_universe.csv"


def load_asset_universe() -> pd.DataFrame:
    assets = pd.read_csv(ASSET_UNIVERSE_PATH)
    assets["sharpe_ratio"] = (assets["expected_return"] - 0.03) / assets["volatility"]
    return assets


def synthetic_price_history(assets: pd.DataFrame, years: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    periods = 252 * years
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=periods)
    prices = {}

    for row in assets.itertuples():
        daily_return = row.expected_return / 252
        daily_vol = row.volatility / np.sqrt(252)
        shocks = rng.normal(daily_return, daily_vol, periods)
        prices[row.symbol] = 100 * np.cumprod(1 + shocks)

    return pd.DataFrame(prices, index=dates)


def fetch_live_price_history(symbols: list[str], years: int = 3) -> pd.DataFrame:
    import yfinance as yf

    tickers = [symbol for symbol in symbols if symbol != "CASH"]
    data = yf.download(tickers, period=f"{years}y", auto_adjust=True, progress=False)
    if data.empty:
        raise RuntimeError("No live data returned by yfinance.")

    close = data["Close"] if "Close" in data else data
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])

    close["CASH"] = 100.0
    return close.dropna(axis=1, how="all").ffill().dropna()


def engineer_features(assets: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    returns = prices.pct_change().dropna()
    annual_return = returns.mean() * 252
    volatility = returns.std() * np.sqrt(252)
    market = returns.mean(axis=1)
    market_var = market.var()

    beta = {}
    for symbol in returns.columns:
        beta[symbol] = returns[symbol].cov(market) / market_var if market_var else 0.0

    engineered = assets.set_index("symbol").copy()
    common_symbols = engineered.index.intersection(returns.columns)
    engineered.loc[common_symbols, "expected_return"] = annual_return.loc[common_symbols]
    engineered.loc[common_symbols, "volatility"] = volatility.loc[common_symbols]
    engineered.loc[common_symbols, "beta"] = pd.Series(beta).loc[common_symbols]
    engineered["sharpe_ratio"] = (engineered["expected_return"] - 0.03) / engineered["volatility"].replace(0, np.nan)
    return engineered.reset_index().fillna(0)
