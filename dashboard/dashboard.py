"""
dashboard.py
============
Plotly Dash interactive dashboard for fraud monitoring.
Reads from data/fraud_dataset.csv (or test.csv) and optionally
calls the detection API for live scoring.

Run with:
    python dashboard/dashboard.py
"""

import os
import sys
import requests
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta

import dash
from dash import dcc, html, dash_table, Input, Output, State, callback
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ─── Paths & Config ───────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
API_URL  = "http://localhost:8000"

FEATURE_COLS = [
    "TransactionAmt", "txn_count_1h", "txn_count_24h", "txn_count_7d",
    "avg_amt_1h", "avg_amt_24h", "avg_amt_7d", "max_amt_24h",
    "amount_zscore_24h", "velocity_risk", "is_night_txn",
]

# ─── Load data ────────────────────────────────────────────────────────────────
def load_data():
    csv_path = DATA_DIR / "fraud_dataset.csv"
    if not csv_path.exists():
        csv_path = DATA_DIR / "test.csv"
    if not csv_path.exists():
        raise FileNotFoundError("No dataset found in data/. Run build_dataset.py first.")
    df = pd.read_csv(csv_path, parse_dates=["timestamp"])
    df["date"] = df["timestamp"].dt.date
    df["hour"] = df["timestamp"].dt.hour
    return df

df_full = load_data()

# ─── Colour palette ───────────────────────────────────────────────────────────
COLORS = {
    "bg":        "#0f1117",
    "card":      "#1a1d27",
    "accent":    "#00d4ff",
    "fraud":     "#ff4757",
    "legit":     "#2ed573",
    "warning":   "#ffa502",
    "text":      "#e8e8e8",
    "subtext":   "#8b8fa8",
}

CARD_STYLE = {
    "background": COLORS["card"],
    "borderRadius": "12px",
    "padding": "20px",
    "margin": "8px",
    "border": f"1px solid #2a2d3e",
    "boxShadow": "0 4px 20px rgba(0,0,0,0.3)",
}

# ─── KPI helper ───────────────────────────────────────────────────────────────
def kpi_card(title, value, sub="", color=COLORS["accent"]):
    return html.Div([
        html.P(title, style={"color": COLORS["subtext"], "fontSize": "12px", "margin": "0 0 4px"}),
        html.H3(value, style={"color": color, "margin": "0", "fontSize": "28px", "fontWeight": "700"}),
        html.P(sub,   style={"color": COLORS["subtext"], "fontSize": "11px", "margin": "4px 0 0"}),
    ], style={**CARD_STYLE, "flex": "1", "minWidth": "160px"})

# ─── App layout ───────────────────────────────────────────────────────────────
app = dash.Dash(
    __name__,
    title="Audit-Trace | Fraud Monitor",
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
)

total_txns   = len(df_full)
total_fraud  = df_full["is_fraud"].sum()
fraud_rate   = df_full["is_fraud"].mean() * 100
total_amount = df_full["TransactionAmt"].sum()

app.layout = html.Div(style={"background": COLORS["bg"], "minHeight": "100vh", "fontFamily": "Inter, sans-serif", "color": COLORS["text"]}, children=[

    # ── Header ──────────────────────────────────────────────────────────────
    html.Div([
        html.Div([
            html.H1("🛡️ Audit-Trace", style={"color": COLORS["accent"], "margin": "0", "fontSize": "24px", "fontWeight": "800"}),
            html.P("Real-time Transaction Fraud Detection Dashboard", style={"color": COLORS["subtext"], "margin": "2px 0 0", "fontSize": "13px"}),
        ]),
        html.Div([
            html.Span(f"Dataset: {total_txns:,} transactions", style={"color": COLORS["subtext"], "fontSize": "12px"}),
        ]),
    ], style={"display": "flex", "justifyContent": "space-between", "alignItems": "center",
              "padding": "16px 24px", "borderBottom": f"1px solid #2a2d3e", "background": COLORS["card"]}),

    # ── KPI Row ─────────────────────────────────────────────────────────────
    html.Div([
        kpi_card("Total Transactions", f"{total_txns:,}", "in dataset"),
        kpi_card("Fraud Cases", f"{total_fraud:,}", f"{fraud_rate:.3f}% fraud rate", COLORS["fraud"]),
        kpi_card("Total Volume", f"${total_amount/1e6:.1f}M", "USD equivalent"),
        kpi_card("Avg Transaction", f"${df_full['TransactionAmt'].mean():,.0f}", "per transaction"),
        kpi_card("Night Transactions", f"{df_full['is_night_txn'].sum():,}", f"{df_full['is_night_txn'].mean()*100:.1f}% of all", COLORS["warning"]),
    ], style={"display": "flex", "flexWrap": "wrap", "padding": "12px 16px"}),

    # ── Charts Row 1 ────────────────────────────────────────────────────────
    html.Div([
        html.Div([
            dcc.Graph(id="fraud_pie", style={"height": "300px"}),
        ], style={**CARD_STYLE, "flex": "1"}),
        html.Div([
            dcc.Graph(id="amt_hist", style={"height": "300px"}),
        ], style={**CARD_STYLE, "flex": "2"}),
        html.Div([
            dcc.Graph(id="velocity_scatter", style={"height": "300px"}),
        ], style={**CARD_STYLE, "flex": "2"}),
    ], style={"display": "flex", "flexWrap": "wrap", "padding": "0 16px"}),

    # ── Charts Row 2 ────────────────────────────────────────────────────────
    html.Div([
        html.Div([
            dcc.Graph(id="hourly_fraud", style={"height": "280px"}),
        ], style={**CARD_STYLE, "flex": "2"}),
        html.Div([
            dcc.Graph(id="feature_importance", style={"height": "280px"}),
        ], style={**CARD_STYLE, "flex": "2"}),
    ], style={"display": "flex", "flexWrap": "wrap", "padding": "0 16px"}),

    # ── Live Detector ───────────────────────────────────────────────────────
    html.Div([
        html.H3("🔍 Live Transaction Scorer", style={"color": COLORS["accent"], "margin": "0 0 16px", "fontSize": "16px"}),
        html.Div([
            html.Div([
                html.Label("Transaction Amount ($)", style={"fontSize": "12px", "color": COLORS["subtext"]}),
                dcc.Input(id="inp_amt",    type="number", value=500,  style={"width": "100%", "padding": "8px", "borderRadius": "6px", "border": "1px solid #3a3d4e", "background": "#0f1117", "color": COLORS["text"]}),
            ], style={"flex": "1", "padding": "0 8px"}),
            html.Div([
                html.Label("# Txns (1h)", style={"fontSize": "12px", "color": COLORS["subtext"]}),
                dcc.Input(id="inp_tc1h",  type="number", value=1,    style={"width": "100%", "padding": "8px", "borderRadius": "6px", "border": "1px solid #3a3d4e", "background": "#0f1117", "color": COLORS["text"]}),
            ], style={"flex": "1", "padding": "0 8px"}),
            html.Div([
                html.Label("# Txns (24h)", style={"fontSize": "12px", "color": COLORS["subtext"]}),
                dcc.Input(id="inp_tc24h", type="number", value=5,    style={"width": "100%", "padding": "8px", "borderRadius": "6px", "border": "1px solid #3a3d4e", "background": "#0f1117", "color": COLORS["text"]}),
            ], style={"flex": "1", "padding": "0 8px"}),
            html.Div([
                html.Label("Avg Amt (24h, $)", style={"fontSize": "12px", "color": COLORS["subtext"]}),
                dcc.Input(id="inp_avg24", type="number", value=200,  style={"width": "100%", "padding": "8px", "borderRadius": "6px", "border": "1px solid #3a3d4e", "background": "#0f1117", "color": COLORS["text"]}),
            ], style={"flex": "1", "padding": "0 8px"}),
            html.Div([
                html.Label("Velocity Risk (0-1)", style={"fontSize": "12px", "color": COLORS["subtext"]}),
                dcc.Input(id="inp_vel",   type="number", value=0.3, min=0, max=1, step=0.01, style={"width": "100%", "padding": "8px", "borderRadius": "6px", "border": "1px solid #3a3d4e", "background": "#0f1117", "color": COLORS["text"]}),
            ], style={"flex": "1", "padding": "0 8px"}),
            html.Div([
                html.Label("Night Txn?", style={"fontSize": "12px", "color": COLORS["subtext"]}),
                dcc.Dropdown(id="inp_night", options=[{"label":"No","value":0},{"label":"Yes","value":1}], value=0,
                             style={"background": "#0f1117", "color": COLORS["text"]}),
            ], style={"flex": "1", "padding": "0 8px"}),
        ], style={"display": "flex", "flexWrap": "wrap", "gap": "8px", "marginBottom": "16px"}),
        html.Button("🔎 Score Transaction", id="btn_score", n_clicks=0,
                    style={"background": COLORS["accent"], "color": "#0f1117", "border": "none",
                           "padding": "10px 24px", "borderRadius": "8px", "cursor": "pointer",
                           "fontWeight": "700", "fontSize": "14px"}),
        html.Div(id="score_result", style={"marginTop": "16px"}),
    ], style={**CARD_STYLE, "margin": "8px 24px"}),

    # ── Recent Fraud Table ───────────────────────────────────────────────────
    html.Div([
        html.H3("🚨 Recent Fraud Transactions", style={"color": COLORS["fraud"], "margin": "0 0 12px", "fontSize": "16px"}),
        dash_table.DataTable(
            id="fraud_table",
            columns=[
                {"name": c, "id": c}
                for c in ["customer_id", "timestamp", "TransactionAmt", "txn_count_24h", "velocity_risk", "is_fraud"]
            ],
            data=df_full[df_full["is_fraud"] == 1].sort_values("TransactionAmt", ascending=False).head(50)[
                ["customer_id", "timestamp", "TransactionAmt", "txn_count_24h", "velocity_risk", "is_fraud"]
            ].to_dict("records"),
            style_table={"overflowX": "auto"},
            style_cell={"background": COLORS["card"], "color": COLORS["text"], "border": "1px solid #2a2d3e", "fontSize": "12px", "padding": "8px"},
            style_header={"background": "#2a2d3e", "fontWeight": "700", "color": COLORS["accent"]},
            style_data_conditional=[
                {"if": {"filter_query": "{is_fraud} = 1"}, "color": COLORS["fraud"], "fontWeight": "600"},
            ],
            page_size=10,
        ),
    ], style={**CARD_STYLE, "margin": "8px 24px"}),

    # ── Footer ──────────────────────────────────────────────────────────────
    html.Div("Audit-Trace Fraud Detection System | XGBoost + FastAPI + Dash",
             style={"textAlign": "center", "color": COLORS["subtext"], "padding": "16px", "fontSize": "11px"}),
])

# ─── Callbacks ────────────────────────────────────────────────────────────────
@app.callback(Output("fraud_pie", "figure"), Input("fraud_pie", "id"))
def update_pie(_):
    counts = df_full["is_fraud"].value_counts()
    fig = px.pie(
        names=["Legitimate", "Fraud"],
        values=[counts.get(0, 0), counts.get(1, 0)],
        color_discrete_sequence=[COLORS["legit"], COLORS["fraud"]],
        title="Transaction Distribution",
        hole=0.5,
    )
    fig.update_layout(paper_bgcolor=COLORS["card"], plot_bgcolor=COLORS["card"], font_color=COLORS["text"], margin=dict(t=40, b=0))
    return fig

@app.callback(Output("amt_hist", "figure"), Input("amt_hist", "id"))
def update_hist(_):
    fig = px.histogram(
        df_full.sample(min(50000, len(df_full))),
        x="TransactionAmt",
        color="is_fraud",
        barmode="overlay",
        nbins=80,
        color_discrete_map={0: COLORS["legit"], 1: COLORS["fraud"]},
        title="Transaction Amount Distribution",
        labels={"TransactionAmt": "Amount ($)", "is_fraud": "Fraud"},
    )
    fig.update_layout(paper_bgcolor=COLORS["card"], plot_bgcolor=COLORS["card"], font_color=COLORS["text"], margin=dict(t=40, b=20))
    return fig

@app.callback(Output("velocity_scatter", "figure"), Input("velocity_scatter", "id"))
def update_scatter(_):
    sample = df_full.sample(min(10000, len(df_full)))
    fig = px.scatter(
        sample,
        x="velocity_risk",
        y="TransactionAmt",
        color="is_fraud",
        color_discrete_map={0: COLORS["legit"], 1: COLORS["fraud"]},
        opacity=0.5,
        title="Velocity Risk vs Amount",
        labels={"velocity_risk": "Velocity Risk", "TransactionAmt": "Amount ($)", "is_fraud": "Fraud"},
    )
    fig.update_layout(paper_bgcolor=COLORS["card"], plot_bgcolor=COLORS["card"], font_color=COLORS["text"], margin=dict(t=40, b=20))
    return fig

@app.callback(Output("hourly_fraud", "figure"), Input("hourly_fraud", "id"))
def update_hourly(_):
    hourly = df_full.groupby("hour")["is_fraud"].agg(["sum", "count"]).reset_index()
    hourly.columns = ["hour", "fraud_count", "total"]
    hourly["fraud_rate"] = hourly["fraud_count"] / hourly["total"] * 100
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=hourly["hour"], y=hourly["total"], name="Total Txns", marker_color=COLORS["accent"], opacity=0.4))
    fig.add_trace(go.Scatter(x=hourly["hour"], y=hourly["fraud_rate"], name="Fraud Rate %", line=dict(color=COLORS["fraud"], width=2)), secondary_y=True)
    fig.update_layout(title="Transactions by Hour", paper_bgcolor=COLORS["card"], plot_bgcolor=COLORS["card"], font_color=COLORS["text"], margin=dict(t=40, b=20), legend=dict(orientation="h"))
    return fig

@app.callback(Output("feature_importance", "figure"), Input("feature_importance", "id"))
def update_fi(_):
    # Proxy feature importance from dataset correlations with fraud
    corrs = df_full[FEATURE_COLS + ["is_fraud"]].corr()["is_fraud"][:-1].abs().sort_values()
    fig = px.bar(
        x=corrs.values, y=corrs.index,
        orientation="h",
        title="Feature Correlation with Fraud",
        labels={"x": "|Correlation|", "y": "Feature"},
        color=corrs.values,
        color_continuous_scale=["#2ed573", "#ffa502", "#ff4757"],
    )
    fig.update_layout(paper_bgcolor=COLORS["card"], plot_bgcolor=COLORS["card"], font_color=COLORS["text"], margin=dict(t=40, b=20), showlegend=False)
    return fig

@app.callback(
    Output("score_result", "children"),
    Input("btn_score", "n_clicks"),
    State("inp_amt",    "value"),
    State("inp_tc1h",  "value"),
    State("inp_tc24h", "value"),
    State("inp_avg24", "value"),
    State("inp_vel",   "value"),
    State("inp_night", "value"),
    prevent_initial_call=True,
)
def score_transaction(n, amt, tc1h, tc24h, avg24, vel, night):
    if n == 0:
        return ""
    amt    = float(amt   or 0)
    tc1h   = int(tc1h   or 0)
    tc24h  = int(tc24h  or 0)
    avg24  = float(avg24 or 0)
    vel    = float(vel   or 0)
    night  = int(night  or 0)

    zscore = (amt - avg24) / (0.5 * avg24 + 1e-9) if avg24 > 0 else 0.0
    zscore = max(-10, min(10, zscore))

    payload = {
        "TransactionAmt":    amt,
        "txn_count_1h":      tc1h,
        "txn_count_24h":     tc24h,
        "txn_count_7d":      tc24h * 7,
        "avg_amt_1h":        avg24,
        "avg_amt_24h":       avg24,
        "avg_amt_7d":        avg24,
        "max_amt_24h":       amt,
        "amount_zscore_24h": zscore,
        "velocity_risk":     vel,
        "is_night_txn":      night,
    }
    try:
        resp  = requests.post(f"{API_URL}/detect", json=payload, timeout=5)
        result = resp.json()
        score  = result.get("fraud_score", 0)
        is_fraud = result.get("is_fraud", False)
        risk   = result.get("risk_level", "UNKNOWN")
        color  = COLORS["fraud"] if is_fraud else COLORS["legit"]
        label  = "🚨 FRAUD DETECTED" if is_fraud else "✅ LEGITIMATE"
        return html.Div([
            html.Div([
                html.H2(label, style={"color": color, "margin": "0", "fontSize": "20px"}),
                html.P(f"Fraud Score: {score:.4f} | Risk: {risk}", style={"color": COLORS["subtext"], "margin": "4px 0 0"}),
            ], style={"background": COLORS["card"], "border": f"2px solid {color}", "borderRadius": "8px", "padding": "16px"})
        ])
    except Exception as e:
        return html.Div(f"⚠️ API not available ({e}). Start the API first: python api/detection_agent.py",
                        style={"color": COLORS["warning"], "padding": "12px", "borderRadius": "8px", "background": "#1a1a2e"})

# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=8050)
