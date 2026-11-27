"""Interactive Plotly charts used by the web app."""

from collections.abc import Mapping

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from portopt import metrics, optimize
from portopt.backtest import Result


def weights_chart(weights: pd.Series) -> go.Figure:
    figure = px.bar(x=weights.index, y=weights.to_numpy(), labels={"x": "Asset", "y": "Weight"})
    figure.update_yaxes(tickformat=".0%")
    return figure


def frontier_chart(
    mu: pd.Series, cov: pd.DataFrame, weights: pd.Series, rate: float, max_weight: float = 1.0
) -> go.Figure:
    cloud, _ = optimize.random_portfolios(3000, mu, cov, rate)
    line = optimize.efficient_frontier(mu, cov, max_weight=max_weight)
    figure = go.Figure()
    figure.add_scatter(
        x=cloud[1],
        y=cloud[0],
        mode="markers",
        name="Random portfolios",
        marker={"color": cloud[2], "size": 4, "colorscale": "Viridis", "showscale": True},
    )
    figure.add_scatter(
        x=line["volatility"], y=line["return"], mode="lines", name="Efficient frontier"
    )
    figure.add_scatter(
        x=np.sqrt(np.diag(cov)),
        y=mu,
        mode="markers+text",
        text=list(mu.index),
        textposition="top center",
        name="Assets",
        marker={"size": 9},
    )
    figure.add_scatter(
        x=[optimize.portfolio_volatility(weights, cov)],
        y=[optimize.portfolio_return(weights, mu)],
        mode="markers",
        name="Selected portfolio",
        marker={"symbol": "star", "size": 18, "color": "red"},
    )
    figure.update_layout(
        xaxis={"title": "Volatility", "tickformat": ".0%"},
        yaxis={"title": "Expected return", "tickformat": ".0%"},
        legend={"orientation": "h", "y": -0.2},
        height=550,
    )
    return figure


def growth_chart(results: Mapping[str, Result]) -> go.Figure:
    figure = go.Figure()
    for name, result in results.items():
        wealth = (1 + result.returns).cumprod()
        figure.add_scatter(x=wealth.index, y=wealth, name=name, mode="lines")
    figure.update_layout(yaxis_title="Growth of 1", legend={"orientation": "h", "y": -0.2})
    return figure


def drawdown_chart(results: Mapping[str, Result]) -> go.Figure:
    figure = go.Figure()
    for name, result in results.items():
        series = metrics.drawdown(result.returns)
        figure.add_scatter(x=series.index, y=series, name=name, mode="lines")
    figure.update_layout(
        yaxis={"title": "Drawdown", "tickformat": ".0%"},
        legend={"orientation": "h", "y": -0.2},
    )
    return figure


def distribution_chart(values: np.ndarray, initial: float, var: float, cvar: float) -> go.Figure:
    figure = px.histogram(x=values[-1], nbins=60, labels={"x": "Value after one year"})
    figure.add_vline(x=initial - var, line_dash="dash", line_color="red", annotation_text="VaR")
    figure.add_vline(
        x=initial - cvar,
        line_dash="dot",
        line_color="gray",
        annotation_text="CVaR",
        annotation_position="top left",
    )
    figure.update_layout(showlegend=False, yaxis_title="Simulations")
    return figure
