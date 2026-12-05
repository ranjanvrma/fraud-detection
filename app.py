import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from fraud_detection.client import FraudBackend
from fraud_detection.features import TX_TYPE_MAP

SAMPLE_PATH = os.path.join("samples", "test_transactions.csv")
REPORTS_DIR = "reports"
REQUIRED_COLS = ["step", "type", "amount", "sender_balance", "receiver_balance"]
BATCH_CHUNK = 5000

COLORS = {
    "LOW RISK": "#34d399",
    "MEDIUM RISK": "#fbbf24",
    "HIGH RISK": "#f87171",
}
EMOJI = {"LOW RISK": "✅", "MEDIUM RISK": "⚠️", "HIGH RISK": "🚨"}
MODEL_NAMES = {"random_forest": "Random Forest", "xgboost": "XGBoost"}
TX_ICONS = {"CASH_IN": "📥", "CASH_OUT": "📤", "DEBIT": "💳", "PAYMENT": "🛍️", "TRANSFER": "🔁"}

PRESETS = {
    "🛍️ Everyday payment": dict(step=120, tx_type="PAYMENT", amount=1250.0, sender=18500.0, receiver=42000.0),
    "🔁 Account drain": dict(step=37, tx_type="TRANSFER", amount=9850.0, sender=10000.0, receiver=0.0),
    "📤 Cash-out mule": dict(step=76, tx_type="CASH_OUT", amount=149500.0, sender=150000.0, receiver=0.0),
}

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="Fraud Risk Simulator",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# =====================================================
# BACKEND (FastAPI client with local fallback)
# =====================================================
def _api_url():
    url = os.environ.get("API_URL")
    if url:
        return url
    try:
        return st.secrets.get("API_URL")
    except Exception:
        return None


@st.cache_resource
def get_backend():
    return FraudBackend(api_url=_api_url())


backend = get_backend()
backend_mode = backend.check()


@st.cache_data(ttl=600, show_spinner=False)
def load_model_info(_backend, mode):
    return _backend.model_info()


info = load_model_info(backend, backend_mode)


# =====================================================
# HELPERS
# =====================================================
def html(markup):
    """Render HTML without markdown mistaking indented lines for code blocks."""
    st.markdown("\n".join(line.strip() for line in markup.strip().splitlines()), unsafe_allow_html=True)


def tile(label, value, sub="", accent="#a78bfa"):
    return (
        f'<div class="tile" style="--accent:{accent}">'
        f'<div class="tile-label">{label}</div>'
        f'<div class="tile-value">{value}</div>'
        f'<div class="tile-sub">{sub}</div>'
        f"</div>"
    )


def style_fig(fig, height):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Outfit, sans-serif", color="#e2e8f0"),
    )
    return fig


def risk_gauge(score, risk):
    color = COLORS[risk]
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number=dict(suffix="%", font=dict(size=58, color=color)),
        gauge=dict(
            axis=dict(range=[0, 100], tickwidth=0, tickfont=dict(color="#64748b", size=11)),
            bar=dict(color=color, thickness=0.3),
            bgcolor="rgba(255,255,255,0.04)",
            borderwidth=0,
            steps=[
                dict(range=[0, 10], color="rgba(52,211,153,0.18)"),
                dict(range=[10, 25], color="rgba(251,191,36,0.18)"),
                dict(range=[25, 100], color="rgba(248,113,113,0.18)"),
            ],
        ),
    ))
    return style_fig(fig, 270)


def money_flow_chart(features, risk):
    after_color = COLORS[risk]
    labels = ["Sender", "Receiver"]
    before = [features["oldbalanceOrg"], features["oldbalanceDest"]]
    after = [features["newbalanceOrig"], features["newbalanceDest"]]

    fig = go.Figure()
    fig.add_bar(name="Before", x=labels, y=before, marker_color="#475569",
                text=[f"{v:,.0f}" for v in before], textposition="outside")
    fig.add_bar(name="After", x=labels, y=after, marker_color=after_color,
                text=[f"{v:,.0f}" for v in after], textposition="outside")
    fig.update_layout(
        barmode="group", bargap=0.35,
        legend=dict(orientation="h", y=1.18, x=0.5, xanchor="center"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.06)", zeroline=False, showticklabels=False),
        xaxis=dict(showgrid=False),
    )
    return style_fig(fig, 270)


def importance_chart(importances, top_n=8):
    series = pd.Series(importances).sort_values(ascending=True).tail(top_n)
    n = len(series)
    # Smooth indigo -> cyan gradient, one shade per bar (smallest = indigo, largest = cyan).
    start, end = (99, 102, 241), (34, 211, 238)
    colors = [
        "#%02x%02x%02x" % tuple(round(s + (e - s) * i / max(n - 1, 1)) for s, e in zip(start, end))
        for i in range(n)
    ]

    fig = go.Figure(go.Bar(
        x=series.values, y=series.index, orientation="h",
        marker=dict(color=colors),
        text=[f"{v:.1%}" for v in series.values], textposition="outside",
    ))
    fig.update_layout(
        xaxis=dict(showgrid=False, showticklabels=False, zeroline=False,
                   range=[0, series.max() * 1.25]),
        yaxis=dict(title=""),
    )
    return style_fig(fig, 330)


def donut_chart(counts):
    labels = list(counts.keys())
    fig = go.Figure(go.Pie(
        labels=[l.replace(" RISK", "").title() for l in labels],
        values=list(counts.values()),
        hole=0.68,
        marker=dict(colors=[COLORS[l] for l in labels], line=dict(color="#0b1020", width=3)),
        textinfo="percent", sort=False,
    ))
    fig.update_layout(legend=dict(orientation="h", y=-0.05, x=0.5, xanchor="center"))
    return style_fig(fig, 300)


def apply_preset(name):
    p = PRESETS[name]
    st.session_state.update(
        step=p["step"], tx_type=p["tx_type"], amount=p["amount"],
        sender_balance=p["sender"], receiver_balance=p["receiver"],
        run_now=True,
    )


def reset_form():
    st.session_state.update(
        step=2, tx_type="PAYMENT", amount=50000.0,
        sender_balance=51000.0, receiver_balance=0.0,
    )
    st.session_state.pop("result", None)


for key, default in dict(step=2, tx_type="TRANSFER", amount=50000.0,
                         sender_balance=51000.0, receiver_balance=0.0).items():
    st.session_state.setdefault(key, default)

# =====================================================
# STYLE
# =====================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp, button, input, textarea {
    font-family: 'Outfit', sans-serif !important;
}

/* ---------- animated aurora background ---------- */
.stApp {
    background: #060914;
    color: #e2e8f0;
}
.stApp::before, .stApp::after {
    content: "";
    position: fixed;
    width: 55vmax; height: 55vmax;
    border-radius: 50%;
    filter: blur(110px);
    opacity: .38;
    z-index: 0;
    pointer-events: none;
}
.stApp::before {
    top: -22vmax; left: -14vmax;
    background: radial-gradient(circle, #6d4aff 0%, transparent 65%);
    animation: drift1 22s ease-in-out infinite alternate;
}
.stApp::after {
    bottom: -26vmax; right: -16vmax;
    background: radial-gradient(circle, #06b6d4 0%, transparent 65%);
    animation: drift2 26s ease-in-out infinite alternate;
}
@keyframes drift1 { to { transform: translate(14vmax, 10vmax) scale(1.15); } }
@keyframes drift2 { to { transform: translate(-12vmax, -8vmax) scale(1.2); } }

.stApp > header, [data-testid="stHeader"] { background: transparent; }
#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }
[data-testid="stAppViewContainer"] > .main, .block-container { position: relative; z-index: 1; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px; }

/* ---------- hero ---------- */
.hero {
    position: relative; overflow: hidden;
    padding: 2.2rem 2.4rem;
    border-radius: 30px;
    background: linear-gradient(135deg, rgba(99,102,241,.22), rgba(6,182,212,.10) 60%, rgba(255,255,255,.04));
    border: 1px solid rgba(255,255,255,.12);
    box-shadow: 0 25px 80px rgba(0,0,0,.45), inset 0 1px 0 rgba(255,255,255,.12);
    backdrop-filter: blur(20px);
}
.hero-title {
    font-size: 3.1rem; font-weight: 800; line-height: 1.05; letter-spacing: -.02em;
    background: linear-gradient(90deg, #ffffff 0%, #c4b5fd 45%, #67e8f9 100%);
    -webkit-background-clip: text; background-clip: text; color: transparent;
}
.hero-sub { color: #aab4c8; font-size: 1.12rem; margin-top: .6rem; max-width: 760px; }
.pill {
    display: inline-flex; align-items: center; gap: .55rem;
    padding: .38rem .95rem; border-radius: 999px; margin-bottom: 1rem;
    font-size: .82rem; font-weight: 600; letter-spacing: .04em;
    background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.14);
}
.dot { width: 9px; height: 9px; border-radius: 50%; background: var(--c); box-shadow: 0 0 0 0 var(--c); animation: pulse 2s infinite; }
@keyframes pulse {
    0% { box-shadow: 0 0 0 0 color-mix(in srgb, var(--c) 70%, transparent); }
    70% { box-shadow: 0 0 0 10px transparent; }
    100% { box-shadow: 0 0 0 0 transparent; }
}

/* ---------- stat tiles ---------- */
.tile {
    padding: 1.05rem 1.2rem; border-radius: 22px; height: 100%;
    background: linear-gradient(160deg, rgba(255,255,255,.085), rgba(255,255,255,.03));
    border: 1px solid rgba(255,255,255,.09);
    border-top: 2px solid var(--accent);
    transition: transform .25s ease, box-shadow .25s ease;
}
.tile:hover { transform: translateY(-4px); box-shadow: 0 16px 40px rgba(0,0,0,.4), 0 0 0 1px var(--accent); }
.tile-label { color: #94a3b8; font-size: .78rem; text-transform: uppercase; letter-spacing: .1em; font-weight: 600; }
.tile-value {
    font-size: clamp(1.25rem, 2.1vw, 1.9rem); font-weight: 700; color: #fff; margin-top: .15rem;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.tile-sub { color: #7c89a0; font-size: .82rem; margin-top: .1rem; }

/* ---------- tabs ---------- */
.stTabs [data-baseweb="tab-list"] {
    gap: .4rem; padding: .35rem; border-radius: 18px; width: fit-content;
    background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.08);
}
.stTabs [data-baseweb="tab"] {
    height: 2.7rem; padding: 0 1.3rem; border-radius: 13px;
    color: #94a3b8; font-weight: 600; background: transparent;
}
.stTabs [aria-selected="true"] {
    color: #fff !important;
    background: linear-gradient(90deg, rgba(99,102,241,.55), rgba(6,182,212,.4)) !important;
}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

/* ---------- glass cards (st.container(border=True)) ---------- */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(160deg, rgba(255,255,255,.075), rgba(255,255,255,.025));
    border: 1px solid rgba(255,255,255,.1) !important;
    border-radius: 26px !important;
    backdrop-filter: blur(18px);
    padding: .6rem .5rem;
    box-shadow: 0 18px 50px rgba(0,0,0,.28);
}
.section-title { font-size: 1.45rem; font-weight: 700; color: #fff; margin: .1rem 0 .15rem; }
.section-sub { color: #8d99b0; font-size: .92rem; margin-bottom: .6rem; }

/* ---------- inputs ---------- */
label, [data-testid="stWidgetLabel"] p { color: #b6c0d4 !important; font-weight: 500 !important; }
.stNumberInput input, [data-baseweb="select"] > div, .stTextInput input {
    background: rgba(255,255,255,.06) !important;
    border: 1px solid rgba(255,255,255,.12) !important;
    border-radius: 14px !important; color: #fff !important;
}
.stNumberInput > div > div { background: transparent !important; border-radius: 14px; }
.stNumberInput button { background: rgba(255,255,255,.05) !important; color: #cbd5e1 !important; }
.stNumberInput input:focus, [data-baseweb="select"] > div:focus-within {
    border-color: #8b5cf6 !important; box-shadow: 0 0 0 3px rgba(139,92,246,.25) !important;
}

/* ---------- buttons ---------- */
.stButton, .stDownloadButton,
[data-testid="stButton"], [data-testid="stDownloadButton"],
.stElementContainer:has(> .stButton), .stElementContainer:has(> .stDownloadButton) { width: 100% !important; }
.stButton > button, .stDownloadButton > button {
    width: 100%; border-radius: 16px; font-weight: 600; font-size: .98rem;
    min-height: 2.9rem; transition: all .25s ease;
}
.stButton > button[kind="primary"] {
    border: none; color: #fff; min-height: 3.3rem; font-size: 1.05rem;
    background: linear-gradient(90deg, #7c3aed, #4f46e5 45%, #06b6d4);
    background-size: 160% 100%; background-position: 0 0;
    box-shadow: 0 10px 30px rgba(99,102,241,.4);
}
.stButton > button[kind="primary"]:hover {
    background-position: 100% 0; transform: translateY(-2px);
    box-shadow: 0 16px 40px rgba(99,102,241,.55);
}
.stButton > button[kind="secondary"], .stDownloadButton > button {
    color: #dbe3f3; background: rgba(255,255,255,.06);
    border: 1px solid rgba(255,255,255,.14);
}
.stButton > button[kind="secondary"]:hover, .stDownloadButton > button:hover {
    border-color: #8b5cf6; color: #fff; transform: translateY(-2px);
    background: rgba(139,92,246,.18);
}

/* ---------- verdict + chips ---------- */
.verdict {
    display: flex; align-items: center; justify-content: space-between; gap: 1rem;
    padding: 1.1rem 1.4rem; border-radius: 20px; margin-bottom: .4rem;
    background: linear-gradient(135deg, color-mix(in srgb, var(--c) 28%, #0b1020), color-mix(in srgb, var(--c) 8%, #0b1020));
    border: 1px solid color-mix(in srgb, var(--c) 55%, transparent);
    box-shadow: 0 0 40px color-mix(in srgb, var(--c) 22%, transparent);
    animation: rise .5s ease both;
}
.verdict-main { font-size: 1.55rem; font-weight: 800; color: #fff; letter-spacing: .01em; }
.verdict-meta { color: #cbd5e1; font-size: .85rem; text-align: right; opacity: .85; }
@keyframes rise { from { opacity: 0; transform: translateY(12px); } to { opacity: 1; transform: none; } }

.chip {
    display: inline-flex; align-items: center; gap: .45rem; margin: .22rem .3rem .22rem 0;
    padding: .5rem .95rem; border-radius: 999px; font-size: .9rem; font-weight: 500;
    background: color-mix(in srgb, var(--c) 14%, transparent);
    border: 1px solid color-mix(in srgb, var(--c) 45%, transparent);
    color: #f1f5f9;
}
.chip-safe { --c: #34d399; }
.chip-warn { --c: #f87171; }

.mini { color: #8d99b0; font-size: .86rem; }

.step-flow { display: flex; flex-wrap: wrap; gap: .6rem; align-items: center; margin: .4rem 0 .2rem; }
.step-node {
    padding: .55rem 1rem; border-radius: 14px; font-weight: 600; font-size: .92rem;
    background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.12);
}
.step-arrow { color: #6366f1; font-weight: 700; }

[data-testid="stFileUploaderDropzone"] {
    background: rgba(255,255,255,.04); border: 1.5px dashed rgba(139,92,246,.5); border-radius: 20px;
}
[data-testid="stDataFrame"] { border-radius: 18px; overflow: hidden; }
[data-testid="stAlert"] { border-radius: 16px; }
hr { border-color: rgba(255,255,255,.08) !important; }

.footer { text-align: center; color: #5f6b82; font-size: .88rem; margin-top: 2.5rem; }
.footer a { color: #a78bfa; text-decoration: none; }

@media (max-width: 768px) {
    .hero { padding: 1.5rem 1.3rem; }
    .hero-title { font-size: 2.1rem; }
    .verdict { flex-direction: column; align-items: flex-start; }
    .verdict-meta { text-align: left; }
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# HERO
# =====================================================
if backend_mode == "api":
    pill = '<span class="pill"><span class="dot" style="--c:#34d399"></span>Connected to FastAPI service</span>'
else:
    pill = '<span class="pill"><span class="dot" style="--c:#fbbf24"></span>Local scoring engine · same model, in-process</span>'

html(f"""
<div class="hero">
    {pill}
    <div class="hero-title">🛡️ Fraud Risk Simulator</div>
    <div class="hero-sub">
        Real-time payment fraud detection powered by a Random Forest trained on 6.3M PaySim
        transactions — scored through a REST API with engineered behavioral signals.
    </div>
</div>
""")

st.write("")

metrics = (info.get("metrics") or {}).get(info.get("best_model") or "") or {}
k1, k2, k3, k4 = st.columns(4)
k1.markdown(tile("Model", MODEL_NAMES.get(info.get("best_model"), info["model_type"]),
                 "selected by F1 on fraud class", "#a78bfa"), unsafe_allow_html=True)
k2.markdown(tile("Recall", f"{metrics['recall']:.1%}" if metrics else "—",
                 "frauds caught", "#34d399"), unsafe_allow_html=True)
k3.markdown(tile("Precision", f"{metrics['precision']:.1%}" if metrics else "—",
                 "alerts that are real fraud", "#22d3ee"), unsafe_allow_html=True)
k4.markdown(tile("ROC-AUC", f"{metrics['roc_auc']:.3f}" if metrics else "—",
                 "ranking quality", "#f472b6"), unsafe_allow_html=True)

st.write("")

tab_single, tab_batch, tab_model = st.tabs(["🔍  Analyze", "📂  Batch scoring", "🧠  Model & API"])

# =====================================================
# TAB 1 — SINGLE TRANSACTION
# =====================================================
with tab_single:
    st.markdown('<div class="mini" style="margin-bottom:.4rem">⚡ Try a scenario</div>', unsafe_allow_html=True)
    cols = st.columns(len(PRESETS))
    for col, name in zip(cols, PRESETS):
        col.button(name, key=f"preset_{name}", on_click=apply_preset, args=(name,))

    st.write("")
    left, right = st.columns([1, 1.25], gap="large")

    with left:
        with st.container(border=True):
            html('<div class="section-title">Transaction details</div>'
                 '<div class="section-sub">Balances are taken <b>before</b> the transaction.</div>')

            a, b = st.columns([1, 1])
            a.number_input("Time step (hour)", min_value=1, max_value=743, key="step")
            b.selectbox("Type", list(TX_TYPE_MAP.keys()), key="tx_type",
                        format_func=lambda t: f"{TX_ICONS[t]}  {t}")

            st.number_input("Amount", min_value=0.0, step=1000.0, format="%.2f", key="amount")
            c, d = st.columns(2)
            c.number_input("Sender balance", min_value=0.0, step=1000.0, format="%.2f", key="sender_balance")
            d.number_input("Receiver balance", min_value=0.0, step=1000.0, format="%.2f", key="receiver_balance")

            st.write("")
            run = st.button("Analyze fraud risk  →", type="primary", key="analyze")
            st.button("Reset", key="reset", on_click=reset_form)

    if run or st.session_state.pop("run_now", False):
        tx = dict(
            step=int(st.session_state.step), type=st.session_state.tx_type,
            amount=float(st.session_state.amount),
            sender_balance=float(st.session_state.sender_balance),
            receiver_balance=float(st.session_state.receiver_balance),
        )
        with st.spinner("Scoring transaction..."):
            result, latency = backend.predict(tx)
        st.session_state["result"] = dict(
            res=result, ms=latency, mode=backend.last_mode, tx=tx,
        )

    with right:
        with st.container(border=True):
            html('<div class="section-title">AI decision engine</div>')
            stored = st.session_state.get("result")

            if not stored:
                html("""
                <div style="text-align:center;padding:3.5rem 1rem;color:#7c89a0">
                    <div style="font-size:3.4rem">🛡️</div>
                    <div style="font-size:1.1rem;margin-top:.5rem;color:#aab4c8">Awaiting a transaction</div>
                    <div class="mini">Pick a scenario above or fill the form and hit <b>Analyze</b>.</div>
                </div>
                """)
            else:
                res, tx = stored["res"], stored["tx"]
                risk, score = res["risk_level"], res["risk_score"]
                feats = res["features"]
                color = COLORS[risk]
                via = "FastAPI" if stored["mode"] == "api" else "local engine"

                html(f"""
                <div class="verdict" style="--c:{color}">
                    <div class="verdict-main">{EMOJI[risk]} {risk}</div>
                    <div class="verdict-meta">P(fraud) = {res['fraud_probability']:.2%}<br>
                    scored in {stored['ms']:.0f} ms via {via}</div>
                </div>
                """)

                st.plotly_chart(risk_gauge(score, risk))

                chips = "".join(
                    f'<span class="chip {"chip-safe" if "No major" in r else "chip-warn"}">'
                    f'{"✓" if "No major" in r else "⚑"} {r}</span>'
                    for r in res["reasons"]
                )
                html(f'<div class="mini" style="margin-bottom:.2rem">Why this score</div>{chips}')

    stored = st.session_state.get("result")
    if stored:
        res, tx = stored["res"], stored["tx"]
        feats, risk = res["features"], res["risk_level"]
        st.write("")

        t1, t2, t3, t4 = st.columns(4)
        t1.markdown(tile("Amount / balance", f"{feats['amount_to_balance_ratio']:.2f}×",
                         "share of sender's funds moved", "#a78bfa"), unsafe_allow_html=True)
        t2.markdown(tile("Sender drained", "Yes" if feats["sender_drained"] else "No",
                         f"left with {feats['newbalanceOrig']:,.0f}",
                         "#f87171" if feats["sender_drained"] else "#34d399"), unsafe_allow_html=True)
        t3.markdown(tile("Receiver empty", "Yes" if feats["dest_was_zero"] else "No",
                         "started at zero balance" if feats["dest_was_zero"] else "had existing balance",
                         "#f87171" if feats["dest_was_zero"] else "#34d399"), unsafe_allow_html=True)
        t4.markdown(tile("Type", f"{TX_ICONS[tx['type']]} {tx['type'].replace('_', ' ').title()}",
                         "higher-risk channel" if tx["type"] in ("TRANSFER", "CASH_OUT") else "lower-risk channel",
                         "#22d3ee"), unsafe_allow_html=True)

        st.write("")
        g1, g2 = st.columns(2, gap="large")
        with g1:
            with st.container(border=True):
                html('<div class="section-title">Money flow</div><div class="section-sub">Balances before vs after</div>')
                st.plotly_chart(money_flow_chart(feats, risk))
        with g2:
            with st.container(border=True):
                html('<div class="section-title">What the model weighs most</div>'
                     '<div class="section-sub">Global feature importance</div>')
                st.plotly_chart(importance_chart(info["feature_importances"]))

# =====================================================
# TAB 2 — BATCH
# =====================================================
with tab_batch:
    with st.container(border=True):
        html('<div class="section-title">Score a batch of transactions</div>'
             '<div class="section-sub">Upload a CSV with columns '
             '<code>step, type, amount, sender_balance, receiver_balance</code> — '
             'every row is scored in a single API call.</div>')

        u1, u2 = st.columns([3, 1], gap="large")
        uploaded = u1.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")
        with u2:
            use_sample = st.button("✨ Load sample data", key="sample_btn")
            template = pd.DataFrame([dict(step=1, type="PAYMENT", amount=100.0,
                                          sender_balance=1000.0, receiver_balance=500.0)])
            st.download_button("⬇ CSV template", template.to_csv(index=False).encode(),
                               file_name="template.csv", mime="text/csv")

    if use_sample:
        st.session_state["use_sample"] = True
    if uploaded is not None:
        st.session_state["use_sample"] = False

    source = None
    if uploaded is not None:
        source = uploaded
    elif st.session_state.get("use_sample") and os.path.exists(SAMPLE_PATH):
        source = SAMPLE_PATH

    if source is None:
        st.write("")
        html("""
        <div style="text-align:center;padding:2.5rem 1rem;color:#7c89a0">
            <div style="font-size:3rem">📂</div>
            <div style="font-size:1.05rem;color:#aab4c8;margin-top:.4rem">No data yet</div>
            <div class="mini">Upload a CSV or load the bundled sample to see risk scores for a whole batch.</div>
        </div>
        """)
    else:
        try:
            raw = pd.read_csv(source)
            missing = [c for c in REQUIRED_COLS if c not in raw.columns]
            if missing:
                st.error(f"Missing required columns: {', '.join(missing)}")
                st.stop()

            df = raw.copy()
            df["type"] = df["type"].astype(str).str.upper().str.strip()
            for col in ["step", "amount", "sender_balance", "receiver_balance"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")

            valid = (
                df["type"].isin(TX_TYPE_MAP)
                & df[["step", "amount", "sender_balance", "receiver_balance"]].notna().all(axis=1)
                & (df["step"] >= 1)
                & (df[["amount", "sender_balance", "receiver_balance"]] >= 0).all(axis=1)
            )
            skipped = int((~valid).sum())
            df = df[valid].reset_index(drop=True)
            if df.empty:
                st.error("No valid rows found — check types (CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER) and non-negative numbers.")
                st.stop()
            df["step"] = df["step"].astype(int)

            rows = df[REQUIRED_COLS].to_dict("records")
            with st.spinner(f"Scoring {len(rows):,} transactions..."):
                results, latency = [], 0.0
                for i in range(0, len(rows), BATCH_CHUNK):
                    part, ms = backend.predict_batch(rows[i:i + BATCH_CHUNK])
                    results.extend(part)
                    latency += ms

            scored = df.assign(
                risk_score=[r["risk_score"] for r in results],
                fraud_probability=[r["fraud_probability"] for r in results],
                risk_level=[r["risk_level"] for r in results],
            ).sort_values("risk_score", ascending=False).reset_index(drop=True)

            counts = {lvl: int((scored["risk_level"] == lvl).sum())
                      for lvl in ("LOW RISK", "MEDIUM RISK", "HIGH RISK")}
            at_risk = scored.loc[scored["risk_level"] == "HIGH RISK", "amount"].sum()

            st.write("")
            s1, s2, s3, s4, s5 = st.columns(5)
            s1.markdown(tile("Scored", f"{len(scored):,}", f"in {latency:.0f} ms", "#a78bfa"), unsafe_allow_html=True)
            s2.markdown(tile("High risk", f"{counts['HIGH RISK']:,}", "needs review", "#f87171"), unsafe_allow_html=True)
            s3.markdown(tile("Medium risk", f"{counts['MEDIUM RISK']:,}", "monitor", "#fbbf24"), unsafe_allow_html=True)
            s4.markdown(tile("Low risk", f"{counts['LOW RISK']:,}", "clear", "#34d399"), unsafe_allow_html=True)
            s5.markdown(tile("Value flagged", f"{at_risk:,.0f}", "in high-risk transactions", "#22d3ee"), unsafe_allow_html=True)

            if skipped:
                st.warning(f"Skipped {skipped} invalid row(s) (unknown type, missing or negative values).")

            st.write("")
            d1, d2 = st.columns([1, 2], gap="large")
            with d1:
                with st.container(border=True):
                    html('<div class="section-title">Risk mix</div>')
                    st.plotly_chart(donut_chart(counts))
            with d2:
                with st.container(border=True):
                    html('<div class="section-title">Scored transactions</div>'
                         '<div class="section-sub">Sorted by risk, highest first</div>')
                    st.dataframe(
                        scored[["risk_level", "risk_score", "fraud_probability", "type",
                                "amount", "sender_balance", "receiver_balance", "step"]],
                        hide_index=True,
                        height=300,
                        column_config={
                            "risk_level": st.column_config.TextColumn("Risk"),
                            "risk_score": st.column_config.ProgressColumn(
                                "Risk score", min_value=0, max_value=100, format="%.1f%%"),
                            "fraud_probability": st.column_config.NumberColumn("P(fraud)", format="%.4f"),
                            "amount": st.column_config.NumberColumn("Amount", format="%.2f"),
                            "sender_balance": st.column_config.NumberColumn("Sender bal.", format="%.2f"),
                            "receiver_balance": st.column_config.NumberColumn("Receiver bal.", format="%.2f"),
                        },
                    )
                    st.download_button("⬇ Download results CSV", scored.to_csv(index=False).encode(),
                                       file_name="fraud_risk_results.csv", mime="text/csv")
        except Exception as exc:  # noqa: BLE001 - surface any parse problem to the user
            st.error(f"Could not process file: {exc}")

# =====================================================
# TAB 3 — MODEL & API
# =====================================================
with tab_model:
    m1, m2 = st.columns([1.1, 1], gap="large")

    with m1:
        with st.container(border=True):
            html('<div class="section-title">Model comparison</div>'
                 f'<div class="section-sub">Held-out test set · decision threshold '
                 f'{info.get("decision_threshold") or "—"}</div>')
            all_metrics = info.get("metrics")
            if all_metrics:
                table = pd.DataFrame(
                    {MODEL_NAMES.get(name, name): vals for name, vals in all_metrics.items() if vals}
                ).T.rename(columns={"precision": "Precision", "recall": "Recall",
                                    "f1": "F1", "roc_auc": "ROC-AUC"})
                table.index.name = "Model"
                st.dataframe(table.style.format("{:.4f}").highlight_max(axis=0, color="rgba(139,92,246,.35)"))
                st.caption(f"Selected: **{MODEL_NAMES.get(info['best_model'], info['best_model'])}** "
                           "(highest F1 on the fraud class). Recall is prioritised — a missed fraud costs far more than a false alarm.")
            else:
                st.info("No evaluation report found. Run `python train.py` to generate one.")

        st.write("")
        with st.container(border=True):
            html('<div class="section-title">How it works</div>')
            html("""
            <div class="step-flow">
                <span class="step-node">📝 Transaction</span><span class="step-arrow">→</span>
                <span class="step-node">🧮 Feature engineering</span><span class="step-arrow">→</span>
                <span class="step-node">🌲 Random Forest</span><span class="step-arrow">→</span>
                <span class="step-node">🎯 Risk score</span>
            </div>
            <div class="mini" style="margin-top:.6rem">
            Engineered signals — amount-to-balance ratio, drained sender, empty receiver, and
            balance-consistency errors — are computed by one shared module used by training,
            the API and this UI, so there is no train/serve skew.
            </div>
            """)

    with m2:
        with st.container(border=True):
            html('<div class="section-title">Feature importance</div>')
            st.plotly_chart(importance_chart(info["feature_importances"], top_n=12))

    cm_path = os.path.join(REPORTS_DIR, "confusion_matrix.png")
    roc_path = os.path.join(REPORTS_DIR, "roc_curve.png")
    if os.path.exists(cm_path) and os.path.exists(roc_path):
        st.write("")
        with st.container(border=True):
            html('<div class="section-title">Evaluation plots</div>')
            p1, p2 = st.columns(2)
            p1.image(cm_path)
            p2.image(roc_path)

    st.write("")
    with st.container(border=True):
        html('<div class="section-title">Use the API directly</div>'
             '<div class="section-sub">The same model is served as a REST service — interactive docs at <code>/docs</code>.</div>')
        st.code(
            'curl -X POST http://localhost:8000/predict \\\n'
            '  -H "Content-Type: application/json" \\\n'
            '  -d \'{"step": 37, "type": "TRANSFER", "amount": 9850, '
            '"sender_balance": 10000, "receiver_balance": 0}\'',
            language="bash",
        )

html("""
<div class="footer">
    Built by <b>Ranjan Verma</b> · scikit-learn · FastAPI · Streamlit ·
    <a href="https://github.com/ranjanvrma/fraud-detection" target="_blank">View source on GitHub</a>
</div>
""")
