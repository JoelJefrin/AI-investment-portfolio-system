import plotly.express as px
import plotly.graph_objects as go


def allocation_pie(portfolio):
    fig = px.pie(
        portfolio,
        names="symbol",
        values="allocation",
        hover_data=["name", "sector"],
        hole=0.45,
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), height=380)
    return fig


def risk_return_scatter(assets, portfolio):
    selected = set(portfolio["symbol"])
    plot_data = assets.copy()
    plot_data["selected"] = plot_data["symbol"].apply(lambda symbol: "Selected" if symbol in selected else "Universe")
    plot_data["marker_size"] = plot_data["sharpe_ratio"].clip(lower=0) + 0.2
    fig = px.scatter(
        plot_data,
        x="volatility",
        y="expected_return",
        color="selected",
        size="marker_size",
        hover_name="symbol",
        hover_data={
            "name": True,
            "sector": True,
            "cluster_theme": True,
            "sharpe_ratio": ":.2f",
            "marker_size": False,
        },
        labels={"volatility": "Annual volatility", "expected_return": "Expected annual return"},
    )
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), height=420)
    return fig


def risk_meter(volatility, risk_label):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=volatility * 100,
            number={"suffix": "%"},
            title={"text": f"{risk_label} portfolio risk"},
            gauge={
                "axis": {"range": [0, 45]},
                "bar": {"color": "#2563eb"},
                "steps": [
                    {"range": [0, 12], "color": "#dcfce7"},
                    {"range": [12, 24], "color": "#fef9c3"},
                    {"range": [24, 45], "color": "#fee2e2"},
                ],
            },
        )
    )
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), height=280)
    return fig
