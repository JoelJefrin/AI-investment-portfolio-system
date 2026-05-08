# Smart Portfolio Recommendation System

A Streamlit machine-learning project that recommends an investment portfolio from a user's investment amount, risk profile, investment duration, preferred sectors, age, and income.

The app includes:

- Risk profiling
- Asset feature engineering
- KMeans asset clustering
- Rule-aware recommendation filtering
- Monte Carlo portfolio optimization
- Return, volatility, Sharpe ratio, and diversification metrics
- Interactive allocation and risk visualizations
- Offline sample data with optional live `yfinance` data

## Project Structure

```text
portfolio-project/
├── app/
│   ├── streamlit_app.py
│   ├── data_loader.py
│   ├── recommendation.py
│   ├── optimizer.py
│   ├── risk_analysis.py
│   └── visualization.py
├── data/
│   └── asset_universe.csv
├── models/
├── notebooks/
├── train_model.py
└── requirements.txt
```

## How To Run

Open PowerShell and run:

```powershell
cd E:\portfolio-project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app\streamlit_app.py
```

Then open the local URL Streamlit prints, usually:

```text
http://localhost:8501
```

## Optional: Train Clusters From The Command Line

```powershell
cd E:\portfolio-project
.\.venv\Scripts\Activate.ps1
python train_model.py
```

This prints each asset's engineered metrics and KMeans cluster.

## Notes

- The app defaults to built-in sample market assumptions, so it can run without internet.
- Enable live market data in the sidebar to fetch recent prices with `yfinance`.
- This is an educational project, not financial advice.
