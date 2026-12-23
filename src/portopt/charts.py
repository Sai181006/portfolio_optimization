"""Interactive Plotly charts used by the web app."""

from collections.abc import Mapping

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from portopt import metrics, optimize
from portopt.backtest import Result

FIRST, SECOND = "#7357c4", "#e39a1b"  # a pair that colour-blind readers can tell apart
GAIN, LOSS, NEUTRAL = "#7357c4", "#cf4257", "#958ea6"


def weights_chart(weights: pd.Series) -> go.Figure:
    figure = px.bar(x=weights.index, y=weights.to_numpy(), labels={"x": "Asset", "y": "Weight"})
    figure.update_traces(marker_color=FIRST)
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
        marker={"symbol": "star", "size": 18, "color": SECOND},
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
    figure.add_vline(x=initial - var, line_dash="dash", line_color=LOSS, annotation_text="VaR")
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


def evidence_chart(verdict: pd.DataFrame, chosen: str) -> go.Figure:
    """The range of plausible results for each target, against a line for doing nothing."""
    order = verdict.sort_values("Sharpe difference")
    figure = go.Figure()
    for name, row in order.iterrows():
        colour = FIRST if name == chosen else NEUTRAL
        figure.add_scatter(
            x=[row["Low 95%"], row["High 95%"]],
            y=[name, name],
            mode="lines",
            line={"color": colour, "width": 12 if name == chosen else 6},
            opacity=0.45,
            hoverinfo="skip",
        )
        figure.add_scatter(
            x=[row["Sharpe difference"]],
            y=[name],
            mode="markers",
            marker={"color": colour, "size": 15 if name == chosen else 9},
            hovertemplate=f"%{{y}}<br>Measured {row['Sharpe difference']:+.2f}<br>"
            f"Plausible {row['Low 95%']:+.2f} to {row['High 95%']:+.2f}<extra></extra>",
        )
    figure.add_vline(x=0, line_color=SECOND, line_width=3)
    figure.add_annotation(
        x=0, y=1, yref="paper", yanchor="bottom", text="Doing nothing", showarrow=False
    )
    for side, text in ((0, "Worse"), (1, "Better")):
        figure.add_annotation(
            x=side,
            y=0,
            xref="paper",
            yref="paper",
            xanchor="right" if side else "left",
            yanchor="top",
            text=text,
            showarrow=False,
        )
    low, high = float(order["Low 95%"].min()), float(order["High 95%"].max())
    # Both sides of the line always show, even when every target lands on one of them.
    low, high = min(low, -0.35 * abs(high)) * 1.08, max(high, 0.35 * abs(low)) * 1.08
    figure.update_xaxes(range=[low, high], showgrid=False, zeroline=False, visible=False)
    # Names sit above their bars, not beside them, so the bars keep the full width on a phone.
    # They start at the line and run toward the wider side, so it never crosses them.
    right = high >= -low
    for name in order.index:
        figure.add_annotation(
            x=0,
            y=name,
            xanchor="left" if right else "right",
            xshift=8 if right else -8,
            yshift=16,
            text=name,
            showarrow=False,
        )
    figure.update_yaxes(visible=False)
    figure.update_layout(
        height=70 + 46 * len(order), showlegend=False, margin={"l": 0, "r": 0, "t": 30, "b": 24}
    )
    return figure
