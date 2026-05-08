from app.data_loader import engineer_features, load_asset_universe, synthetic_price_history
from app.recommendation import cluster_assets


def main() -> None:
    assets = load_asset_universe()
    prices = synthetic_price_history(assets)
    engineered = engineer_features(assets, prices)
    clustered = cluster_assets(engineered)
    columns = ["symbol", "name", "sector", "expected_return", "volatility", "sharpe_ratio", "cluster", "cluster_theme"]
    print(clustered[columns].sort_values(["cluster_theme", "symbol"]).to_string(index=False))


if __name__ == "__main__":
    main()
