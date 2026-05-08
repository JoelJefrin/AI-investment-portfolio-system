import sys
from pathlib import Path

import pandas as pd
import streamlit as st

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.data_loader import engineer_features, fetch_live_price_history, load_asset_universe, synthetic_price_history
from app.optimizer import optimize_portfolio
from app.recommendation import cluster_assets, explain_recommendation, recommend_assets
from app.risk_analysis import calculate_risk_profile
from app.visualization import allocation_pie, risk_meter, risk_return_scatter


st.set_page_config(page_title="Smart Portfolio Recommendation System", layout="wide")

st.title("Smart Portfolio Recommendation System")
st.caption("Educational ML portfolio recommender using risk scoring, clustering, and Monte Carlo optimization.")

with st.sidebar:
    st.header("Investor Profile")
    investment_amount = st.number_input("Investment amount (INR)", min_value=1000, value=100000, step=5000)
    age = st.slider("Age", 18, 75, 28)
    monthly_income = st.number_input("Monthly income (INR)", min_value=0, value=80000, step=5000)
    risk_level = st.selectbox("Self-selected risk level", ["Low", "Medium", "High"], index=1)
    goal = st.selectbox("Investment goal", ["Capital protection", "Balanced growth", "Long-term wealth"], index=1)
    duration_years = st.slider("Investment duration (years)", 1, 20, 7)
    preferred_sectors = st.multiselect(
        "Preferred sectors",
        ["Technology", "Healthcare", "Finance", "Energy", "Real Estate"],
        default=["Technology", "Healthcare"],
    )
    use_live_data = st.toggle("Use live yfinance data", value=False)
    run_button = st.button("Generate Portfolio", type="primary", use_container_width=True)

if not preferred_sectors:
    preferred_sectors = ["Technology", "Healthcare"]

assets = load_asset_universe()

try:
    if use_live_data:
        prices = fetch_live_price_history(assets["symbol"].tolist())
    else:
        prices = synthetic_price_history(assets)
    assets = engineer_features(assets, prices)
    data_status = "Live market data loaded." if use_live_data else "Offline sample market data loaded."
except Exception as exc:
    prices = synthetic_price_history(assets)
    assets = engineer_features(assets, prices)
    data_status = f"Live data unavailable, using offline sample data. Details: {exc}"

risk_profile = calculate_risk_profile(age, monthly_income, risk_level, duration_years, goal)
clustered_assets = cluster_assets(assets)
recommended_assets = recommend_assets(clustered_assets, risk_profile.label, preferred_sectors)
portfolio, metrics = optimize_portfolio(recommended_assets, risk_profile.label)
portfolio["amount"] = portfolio["allocation"] * investment_amount

top_metrics = st.columns(5)
top_metrics[0].metric("Risk profile", risk_profile.label, f"Score {risk_profile.score}/12")
top_metrics[1].metric("Expected return", f"{metrics['expected_return'] * 100:.2f}%")
top_metrics[2].metric("Portfolio risk", f"{metrics['volatility'] * 100:.2f}%")
top_metrics[3].metric("Sharpe ratio", f"{metrics['sharpe_ratio']:.2f}")
top_metrics[4].metric("Diversification", f"{metrics['diversification_score'] * 100:.1f}%")

st.info(data_status)

left, right = st.columns([1.15, 0.85])

with left:
    st.subheader("Recommended Allocation")
    display_portfolio = portfolio[
        ["symbol", "name", "asset_type", "sector", "risk_bucket", "allocation", "amount", "expected_return", "volatility"]
    ].copy()
    display_portfolio["allocation"] = display_portfolio["allocation"].map(lambda value: f"{value * 100:.2f}%")
    display_portfolio["amount"] = display_portfolio["amount"].map(lambda value: f"₹{value:,.0f}")
    display_portfolio["expected_return"] = display_portfolio["expected_return"].map(lambda value: f"{value * 100:.2f}%")
    display_portfolio["volatility"] = display_portfolio["volatility"].map(lambda value: f"{value * 100:.2f}%")
    st.dataframe(display_portfolio, use_container_width=True, hide_index=True)
    st.write(explain_recommendation(risk_profile.label, preferred_sectors, portfolio))

with right:
    st.plotly_chart(allocation_pie(portfolio), use_container_width=True)

chart_left, chart_right = st.columns([1.2, 0.8])

with chart_left:
    st.subheader("Asset Risk vs Return")
    st.plotly_chart(risk_return_scatter(clustered_assets, portfolio), use_container_width=True)

with chart_right:
    st.subheader("Risk Meter")
    st.plotly_chart(risk_meter(metrics["volatility"], risk_profile.label), use_container_width=True)

st.subheader("Clustered Asset Universe")
cluster_table = clustered_assets[
    ["symbol", "name", "sector", "risk_bucket", "cluster_theme", "expected_return", "volatility", "sharpe_ratio"]
].copy()
for column in ["expected_return", "volatility"]:
    cluster_table[column] = cluster_table[column].map(lambda value: f"{value * 100:.2f}%")
cluster_table["sharpe_ratio"] = cluster_table["sharpe_ratio"].map(lambda value: f"{value:.2f}")
st.dataframe(cluster_table, use_container_width=True, hide_index=True)

st.caption("This project is for learning and demonstration only. It is not investment advice.")
