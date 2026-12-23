"""Interactive Plotly charts used by the web app."""

from collections.abc import Mapping

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from portopt import metrics, optimize
from portopt.backtest import Result

FIRST, SECOND = "#257de0", "#f47230"  # a pair that colour-blind readers can tell apart
GAIN, LOSS, NEUTRAL = "#257de0", "#dc3c3d", "#9c9c9c"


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


def _paired_bars(first: pd.Series, second: pd.Series, names: tuple[str, str]) -> go.Figure:
    """Two horizontal bars per holding, largest first."""
    order = first.sort_values().index
    figure = go.Figure()
    # Drawn bottom to top, so the second series goes in first to appear underneath.
    for series, name, colour in ((second, names[1], SECOND), (first, names[0], FIRST)):
        figure.add_bar(
            y=list(order),
            x=series[order],
            name=name,
            orientation="h",
            marker_color=colour,
            text=[f"{abs(value) if abs(value) < 0.005 else value:.0%}" for value in series[order]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate=f"%{{y}}<br>{name}: %{{x:.1%}}<extra></extra>",
        )
    figure.update_layout(
        height=90 + 46 * len(order),
        bargap=0.3,
        bargroupgap=0.08,
        margin={"l": 0, "r": 40, "t": 30, "b": 0},
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "traceorder": "reversed"},
    )
    figure.update_xaxes(visible=False)
    return figure


def exposure_chart(weights: pd.Series, risk: pd.Series) -> go.Figure:
    return _paired_bars(weights, risk, ("Share of money", "Share of risk"))


def change_chart(now: pd.Series, after: pd.Series) -> go.Figure:
    return _paired_bars(now, after, ("Now", "After"))


def comparison_chart(lines: Mapping[str, pd.Series]) -> go.Figure:
    """Each line restarted at 100 on the first day they share."""
    frame = pd.DataFrame(dict(lines)).dropna()
    frame = frame / frame.iloc[0] * 100
    figure = go.Figure()
    for name, colour in zip(frame.columns, (FIRST, NEUTRAL), strict=False):
        figure.add_scatter(
            x=frame.index,
            y=frame[name],
            name=name,
            mode="lines",
            line={"color": colour, "width": 2},
            hovertemplate="%{y:.0f}",
        )
    figure.update_layout(
        hovermode="x unified",
        height=340,
        margin={"l": 0, "r": 0, "t": 30, "b": 0},
        yaxis_title="Start = 100",
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom"},
    )
    return figure


def shock_chart(changes: pd.Series, text: list[str]) -> go.Figure:
    order = changes.sort_values(ascending=False)
    labels = dict(zip(changes.index, text, strict=True))
    figure = go.Figure(
        go.Bar(
            y=list(order.index),
            x=order,
            orientation="h",
            marker_color=[GAIN if value >= 0 else LOSS for value in order],
            text=[labels[name] for name in order.index],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{text}<extra></extra>",
        )
    )
    reach = float(order.abs().max()) or 1.0
    figure.update_xaxes(
        visible=False, range=[min(order.min(), 0) - 0.2 * reach, max(order.max(), 0) + 0.2 * reach]
    )
    figure.update_layout(
        height=60 + 36 * len(order), bargap=0.35, margin={"l": 0, "r": 0, "t": 10, "b": 0}
    )
    return figure


def correlation_chart(returns: pd.DataFrame) -> go.Figure:
    """Lower triangle only: the other half would repeat it."""
    table = returns.corr()
    shown = table.where(np.tril(np.ones(table.shape, dtype=bool), -1)).iloc[1:, :-1]
    figure = go.Figure(
        go.Heatmap(
            z=shown,
            x=list(shown.columns),
            y=list(shown.index),
            zmin=-1,
            zmax=1,
            colorscale=[[0, SECOND], [0.5, "#efefef"], [1, FIRST]],
            text=shown.map(lambda v: "" if pd.isna(v) else f"{v:.2f}"),
            texttemplate="%{text}",
            textfont={"color": "#191919"},
            xgap=2,
            ygap=2,
            hoverongaps=False,
            hovertemplate="%{y} and %{x}: %{z:.2f}<extra></extra>",
            showscale=False,
        )
    )
    figure.update_yaxes(autorange="reversed", showgrid=False)
    figure.update_xaxes(showgrid=False)
    figure.update_layout(height=110 + 38 * len(shown), margin={"l": 0, "r": 0, "t": 10, "b": 0})
    return figure
