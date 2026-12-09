"""Graphiques partagés entre l'application et sa démonstration."""

import pandas as pd
import plotly.graph_objects as go

from front.presentation import mois, nombre


def forecast_figure(forecasts, history, atc3, reference=False):
    predictions = forecasts.loc[forecasts.atc3.eq(atc3)].sort_values("horizon")
    observed = history.loc[history.atc3.eq(atc3)].sort_values("periode").copy()
    observed["periode"] = pd.to_datetime(observed.periode)
    observed = observed.loc[observed.periode.ge(observed.periode.max() - pd.DateOffset(months=17))]
    dates = pd.to_datetime(predictions.mois_cible)
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=observed.periode,
            y=observed.nombre_boites,
            mode="lines",
            name="Consommations connues",
            line={"color": "#365f70", "width": 2.6},
            customdata=[
                [mois(d), nombre(v)] for d, v in zip(observed.periode, observed.nombre_boites)
            ],
            hovertemplate="%{customdata[0]}<br><b>%{customdata[1]} boîtes</b><extra>Observé</extra>",
        )
    )
    valid = predictions.p10.notna() & predictions.p90.notna()
    if valid.any():
        figure.add_trace(
            go.Scatter(
                x=dates[valid],
                y=predictions.loc[valid, "p90"],
                mode="lines",
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=dates[valid],
                y=predictions.loc[valid, "p10"],
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor="rgba(18,108,88,.12)",
                name="Plage du modèle",
                hoverinfo="skip",
            )
        )
    figure.add_trace(
        go.Scatter(
            x=dates,
            y=predictions.prevision_boites,
            mode="lines+markers",
            name="Prévisions à 1, 3 et 6 mois",
            line={"color": "#126c58", "width": 3, "dash": "dot"},
            marker={"size": 11, "line": {"color": "white", "width": 2}},
            customdata=[
                [mois(r.mois_cible), nombre(r.prevision_boites), r.horizon]
                for r in predictions.itertuples()
            ],
            hovertemplate="%{customdata[0]}<br><b>%{customdata[1]} boîtes</b><br>À %{customdata[2]} mois<extra>Prévision</extra>",
        )
    )
    for row in predictions.itertuples():
        figure.add_annotation(
            x=pd.Timestamp(row.mois_cible),
            y=row.prevision_boites,
            text=f"{row.horizon} mois",
            showarrow=False,
            yshift=20,
            font={"size": 11, "color": "#126c58"},
        )
    if reference:
        figure.add_trace(
            go.Scatter(
                x=dates,
                y=predictions.prevision_naive,
                mode="markers",
                name="Référence saisonnière",
                marker={"symbol": "x", "color": "#B18145", "size": 9},
            )
        )
    if not observed.empty and not dates.empty:
        start, end = observed.periode.max(), dates.min()
        if end > start + pd.DateOffset(months=1):
            figure.add_vrect(
                x0=start, x1=end, fillcolor="#e7ece8", opacity=0.45, line_width=0, layer="below"
            )
    ticks = (
        pd.date_range(observed.periode.min(), dates.max(), freq="4MS")
        if not observed.empty
        else dates
    )
    figure.update_layout(
        template="plotly_white",
        height=390,
        margin={"l": 4, "r": 18, "t": 35, "b": 25},
        yaxis_title="Boîtes",
        xaxis_title=None,
        paper_bgcolor="white",
        plot_bgcolor="white",
        legend={"orientation": "h", "y": -0.24, "x": 0, "font": {"size": 11}},
        hovermode="closest",
        font={"family": "Inter, Segoe UI, sans-serif", "color": "#284a40"},
        xaxis={
            "tickvals": ticks,
            "ticktext": [mois(d, court=True) for d in ticks],
            "showgrid": False,
            "tickfont": {"size": 10},
        },
        yaxis={
            "gridcolor": "#eef2ef",
            "zeroline": False,
            "tickformat": ".2~s",
            "rangemode": "tozero",
        },
    )
    return figure


def forecast_figure_static(forecasts, history, atc3):
    """Figure de présentation exportable, à partir des mêmes résultats que l'interface."""
    import matplotlib.pyplot as plt

    predictions = forecasts.loc[forecasts.atc3.eq(atc3)].sort_values("horizon")
    observed = history.loc[history.atc3.eq(atc3)].sort_values("periode")
    dates = pd.to_datetime(predictions.mois_cible)
    fig, ax = plt.subplots(figsize=(10, 3.7))
    ax.plot(
        observed.periode,
        observed.nombre_boites / 1e6,
        color="#344F69",
        label="Consommations connues",
    )
    ax.plot(
        dates,
        predictions.prevision_boites / 1e6,
        "o-",
        color="#207B6B",
        label="Chronos + LoRA · H1/H3/H6",
    )
    if predictions.p10.notna().all():
        ax.fill_between(
            dates,
            predictions.p10 / 1e6,
            predictions.p90 / 1e6,
            color="#207B6B",
            alpha=0.15,
            label="P10–P90 non calibrés",
        )
    ax.set(
        title=f"{atc3} — historique disponible et prévisions",
        ylabel="Millions de boîtes",
        xlabel="Mois",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.15)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    return fig
