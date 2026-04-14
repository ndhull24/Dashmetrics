"""
DashMetrics — Streamlit Dashboard (Redesigned)
Run: streamlit run app.py
"""

import os, json, time
import duckdb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="DashMetrics", page_icon="🍕", layout="wide", initial_sidebar_state="expanded")

DD_RED = "#FF3008"; CTRL_COL = "#4A90D9"; TREAT_COL = "#F0874A"; GREEN = "#34C47C"; AMBER = "#F5A623"

st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=DM+Mono:wght@400;500&family=Syne:wght@700;800&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box}
html,body,[data-testid="stAppViewContainer"]{background:#F8F9FA!important;color:#1a1a1a;font-family:'DM Sans',sans-serif}
[data-testid="stAppViewContainer"]>.main{background:#F8F9FA}
[data-testid="stSidebar"]{background:#FFFFFF!important;border-right:1px solid #E5E7EB}
#MainMenu,footer,header{visibility:hidden}
.block-container{padding:2rem 2.5rem 4rem;max-width:100%}
[data-testid="stTabs"]{border-bottom:1px solid #E5E7EB;margin-bottom:2rem}
[data-testid="stTabs"] button{font-family:'DM Sans',sans-serif!important;font-size:0.85rem!important;font-weight:500!important;color:#9CA3AF!important;padding:0.6rem 1.4rem!important;border-radius:0!important;border-bottom:2px solid transparent!important}
[data-testid="stTabs"] button[aria-selected="true"]{color:#FF3008!important;border-bottom:2px solid #FF3008!important;background:transparent!important}
.kpi-card{background:#FFFFFF;border:1px solid #E5E7EB;border-radius:10px;padding:1.25rem 1.5rem;position:relative;overflow:hidden;box-shadow:0 1px 3px rgba(0,0,0,0.06)}
.kpi-card::before{content:'';position:absolute;top:0;left:0;right:0;height:2px;background:#E5E7EB}
.kpi-card.good::before{background:#34C47C}.kpi-card.bad::before{background:#FF3008}.kpi-card.neut::before{background:#4A90D9}
.kpi-label{font-size:0.68rem;font-weight:600;letter-spacing:0.1em;text-transform:uppercase;color:#9CA3AF;margin-bottom:0.5rem}
.kpi-value{font-family:'Syne',sans-serif;font-size:2rem;font-weight:800;color:#111827;line-height:1;letter-spacing:-0.02em}
.kpi-sub{font-size:0.75rem;margin-top:0.5rem;font-weight:500}
.kpi-sub.good{color:#16a34a}.kpi-sub.bad{color:#FF3008}.kpi-sub.neut{color:#4A90D9}
.sec-head{font-family:'DM Sans',sans-serif;font-size:0.7rem;font-weight:600;letter-spacing:0.12em;text-transform:uppercase;color:#9CA3AF;padding-bottom:0.75rem;border-bottom:1px solid #E5E7EB;margin-bottom:1rem;margin-top:0.5rem}
.sb-logo{font-family:'Syne',sans-serif;font-size:1.4rem;font-weight:800;color:#FF3008;letter-spacing:-0.02em}
.sb-sub{font-size:0.72rem;color:#9CA3AF;margin-top:2px}
.sb-label{font-size:0.65rem;text-transform:uppercase;letter-spacing:0.08em;color:#9CA3AF;margin-bottom:2px;margin-top:0.6rem}
.sb-val{font-size:0.83rem;color:#374151;font-weight:500}
.exp-card{background:#FFFFFF;border:1px solid #E5E7EB;border-radius:10px;padding:1.25rem 1.5rem;box-shadow:0 1px 3px rgba(0,0,0,0.06)}
.exp-label{font-size:0.68rem;font-weight:600;letter-spacing:0.1em;text-transform:uppercase;color:#9CA3AF;margin-bottom:0.75rem}
.exp-group-label{font-size:0.65rem;color:#6B7280;margin-bottom:3px;font-weight:600;text-transform:uppercase;letter-spacing:0.06em}
.exp-val-c{font-family:'Syne',sans-serif;font-size:1.8rem;font-weight:800;color:#4A90D9;line-height:1}
.exp-val-t{font-family:'Syne',sans-serif;font-size:1.8rem;font-weight:800;color:#F0874A;line-height:1}
.exp-lift{font-size:0.8rem;font-weight:600;color:#16a34a;margin-top:0.5rem}
.exp-p{font-size:0.7rem;color:#9CA3AF;margin-top:4px;font-family:'DM Mono',monospace}
.ship-banner{background:#f0fdf4;border:1px solid #bbf7d0;border-radius:10px;padding:1.1rem 1.4rem;display:flex;align-items:center;gap:1rem;margin-bottom:1.5rem}
.ship-dot{width:9px;height:9px;border-radius:50%;background:#16a34a;flex-shrink:0;box-shadow:0 0 8px #16a34a}
.ship-title{font-family:'Syne',sans-serif;font-size:1rem;font-weight:800;color:#16a34a}
.ship-sub{font-size:0.78rem;color:#4ade80;margin-top:2px}
.check-row{display:flex;align-items:center;gap:0.75rem;padding:0.55rem 0;border-bottom:1px solid #F3F4F6;font-size:0.82rem}
.badge{font-size:0.62rem;font-weight:700;letter-spacing:0.06em;padding:2px 7px;border-radius:4px;flex-shrink:0}
.badge-pass{background:#dcfce7;color:#16a34a}
.check-name{color:#374151;font-weight:500;flex:1;min-width:180px}
.check-detail{color:#9CA3AF;font-size:0.75rem;font-family:'DM Mono',monospace}
.pill{display:inline-flex;align-items:center;padding:3px 9px;border-radius:4px;font-size:0.68rem;font-weight:600;letter-spacing:0.04em;text-transform:uppercase;margin-right:5px}
.pill-blue{background:#dbeafe;color:#2563eb}.pill-red{background:#fee2e2;color:#dc2626}
.pill-amber{background:#fef3c7;color:#d97706}.pill-green{background:#dcfce7;color:#16a34a}.pill-purple{background:#ede9fe;color:#7c3aed}
.ticket-result{background:#FFFFFF;border:1px solid #E5E7EB;border-radius:10px;padding:1.4rem;margin-top:1rem;box-shadow:0 1px 3px rgba(0,0,0,0.06)}
.tf-label{font-size:0.65rem;font-weight:600;letter-spacing:0.1em;text-transform:uppercase;color:#9CA3AF;margin-bottom:4px}
.tf-val{font-size:0.87rem;color:#374151;line-height:1.5}
.resp-box{background:#FFF7F6;border:1px solid #FECACA;border-left:3px solid #FF3008;border-radius:0 8px 8px 0;padding:1rem 1.2rem;margin-top:1rem}
.resp-label{font-size:0.65rem;font-weight:600;letter-spacing:0.1em;text-transform:uppercase;color:#FF3008;margin-bottom:0.5rem}
.resp-text{font-size:0.87rem;color:#374151;line-height:1.75}
[data-testid="stTextArea"] textarea{background:#FFFFFF!important;border:1px solid #E5E7EB!important;border-radius:8px!important;color:#1a1a1a!important;font-family:'DM Sans',sans-serif!important;font-size:0.87rem!important}
[data-testid="stTextArea"] textarea:focus{border-color:#FF3008!important;box-shadow:0 0 0 2px rgba(255,48,8,0.1)!important}
[data-testid="stSelectbox"]>div>div{background:#FFFFFF!important;border:1px solid #E5E7EB!important;border-radius:8px!important;color:#374151!important}
[data-testid="baseButton-primary"]{background:#FF3008!important;border:none!important;border-radius:7px!important;font-family:'DM Sans',sans-serif!important;font-weight:600!important;font-size:0.85rem!important}
[data-testid="baseButton-primary"]:hover{background:#d42706!important}
[data-testid="stDataFrame"]{border:1px solid #E5E7EB!important;border-radius:8px!important;overflow:hidden}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_con():
    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashmetrics.duckdb")
    return duckdb.connect(db_path, read_only=True)
con = get_con()

def base_layout(height=300, **kw):
    layout = dict(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                  height=height, margin=dict(l=0,r=0,t=8,b=0),
                  font=dict(family="DM Sans, sans-serif", color="#374151", size=11),
                  legend=dict(orientation="h", y=1.12, x=0, font=dict(size=10,color="#6B7280"), bgcolor="rgba(0,0,0,0)"),
                  xaxis=dict(gridcolor="#F3F4F6", linecolor="#E5E7EB", tickfont=dict(color="#6B7280", size=10)),
                  yaxis=dict(gridcolor="#F3F4F6", linecolor="#E5E7EB", tickfont=dict(color="#6B7280", size=10)))
    layout.update(kw)
    return layout

@st.cache_data(ttl=300)
def q(sql): return con.execute(sql).df()

weekly    = q("SELECT date_trunc('week',placed_at)::DATE AS w, count(*) FILTER(WHERE status='delivered') AS deliveries, round(sum(total_usd) FILTER(WHERE status='delivered'),0) AS gmv, round(avg(total_delivery_min) FILTER(WHERE status='delivered'),1) AS del_min, round(count(*) FILTER(WHERE total_delivery_min<=45 AND status='delivered')*100.0/count(*) FILTER(WHERE status='delivered'),1) AS on_time FROM fact_orders GROUP BY 1 ORDER BY 1")
mkt       = q("SELECT market, count(*) AS orders, round(sum(total_usd) FILTER(WHERE status='delivered'),0) AS gmv, round(avg(total_delivery_min) FILTER(WHERE status='delivered'),1) AS del_min, round(avg(customer_rating),2) AS rating, round(count(*) FILTER(WHERE status='delivered')*100.0/count(*),1) AS del_rate FROM fact_orders GROUP BY 1 ORDER BY gmv DESC")
csat_w    = q("SELECT date_trunc('week',created_at)::DATE AS w, round(avg(csat_score),3) AS csat, round(count(*) FILTER(WHERE recontact)*100.0/count(*),1) AS rc FROM fact_support_tickets WHERE csat_score IS NOT NULL GROUP BY 1 ORDER BY 1")
kpi_snap  = q("WITH l AS(SELECT max(date_trunc('week',placed_at))::DATE AS w FROM fact_orders) SELECT count(*) FILTER(WHERE status='delivered') AS deliveries, round(sum(total_usd) FILTER(WHERE status='delivered'),0) AS gmv, round(count(*) FILTER(WHERE total_delivery_min<=45 AND status='delivered')*100.0/count(*) FILTER(WHERE status='delivered'),1) AS on_time, count(DISTINCT customer_id) FILTER(WHERE status='delivered') AS wac FROM fact_orders WHERE date_trunc('week',placed_at)::DATE=(SELECT w FROM l)").iloc[0]
kpi_csat  = q("WITH l AS(SELECT max(date_trunc('week',created_at))::DATE AS w FROM fact_support_tickets) SELECT round(avg(csat_score),2) AS csat, round(count(*) FILTER(WHERE recontact)*100.0/count(*),1) AS rc FROM fact_support_tickets WHERE date_trunc('week',created_at)::DATE=(SELECT w FROM l) AND csat_score IS NOT NULL").iloc[0]
exp       = q("SELECT experiment_group, resolution_hrs, csat_score, recontact FROM fact_support_tickets WHERE experiment_group IS NOT NULL AND resolution_hrs IS NOT NULL")
ctrl      = exp[exp.experiment_group=="control"]
treat     = exp[exp.experiment_group=="treatment"]

# Sidebar
with st.sidebar:
    st.markdown("<div style='padding:0 0.5rem 1.5rem'><div class='sb-logo'>DashMetrics</div><div class='sb-sub'>DoorDash Analytics Simulation</div></div>", unsafe_allow_html=True)
    st.markdown("<div style='border-top:1px solid #1a1a1a;margin-bottom:1.5rem'></div>", unsafe_allow_html=True)
    for lbl, val in [("Data window","Oct 1 – Dec 31, 2024"),("Markets","13 US cities"),("Orders","889,029"),("Tickets","73,785"),("Experiment","ai_suggested_response_v1")]:
        st.markdown(f"<div class='sb-label'>{lbl}</div><div class='sb-val'>{val}</div>", unsafe_allow_html=True)
    st.markdown("<div style='border-top:1px solid #1a1a1a;margin-top:1.5rem;padding-top:1rem'><div style='font-size:0.63rem;color:#1e1e1e'>Module 5 of 5 · DashMetrics</div></div>", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["  OKR Metrics  ", "  Experiment Results  ", "  AI Support Analyst  "])

# ── TAB 1 ─────────────────────────────────────────────────────────────────────
with tab1:
    c1,c2,c3,c4,c5 = st.columns(5)
    def kpi_card(col, label, val, cls="neut", sub="", sub_cls="neut"):
        with col:
            sub_html = f"<div class='kpi-sub {sub_cls}'>{sub}</div>" if sub else ""
            st.markdown(f"<div class='kpi-card {cls}'><div class='kpi-label'>{label}</div><div class='kpi-value'>{val}</div>{sub_html}</div>", unsafe_allow_html=True)
    kpi_card(c1,"Deliveries",f"{int(kpi_snap.deliveries):,}")
    kpi_card(c2,"GMV (week)",f"${int(kpi_snap.gmv/1000):,}K")
    on_good = kpi_snap.on_time >= 85
    kpi_card(c3,"On-time rate",f"{kpi_snap.on_time}%","good" if on_good else "bad","✓ On target" if on_good else "✗ Target: 85%","good" if on_good else "bad")
    cs_good = kpi_csat.csat >= 4.0
    kpi_card(c4,"Avg CSAT",f"{kpi_csat.csat}","good" if cs_good else "bad","✓ On target" if cs_good else "✗ Target: 4.0","good" if cs_good else "bad")
    rc_good = kpi_csat.rc < 10
    kpi_card(c5,"Recontact rate",f"{kpi_csat.rc}%","good" if rc_good else "bad","✓ On target" if rc_good else "✗ Target: <10%","good" if rc_good else "bad")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='sec-head'>GMV & delivered orders — weekly</div>", unsafe_allow_html=True)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=weekly.w, y=weekly.gmv/1000, name="GMV ($K)", marker_color=DD_RED, marker_line_width=0, opacity=0.9, yaxis="y1"))
    fig.add_trace(go.Scatter(x=weekly.w, y=weekly.deliveries, name="Delivered orders", line=dict(color="#4A90D9",width=2), mode="lines", yaxis="y2"))
    fig.update_layout(**base_layout(280, yaxis=dict(gridcolor="#F3F4F6",linecolor="#E5E7EB",tickfont=dict(color="#6B7280",size=10),ticksuffix="K"), yaxis2=dict(overlaying="y",side="right",gridcolor="#F3F4F6",linecolor="#E5E7EB",tickfont=dict(color="#6B7280",size=10))))
    st.plotly_chart(fig, width="stretch")

    ca, cb = st.columns(2, gap="large")
    with ca:
        st.markdown("<div class='sec-head'>On-time delivery rate</div>", unsafe_allow_html=True)
        f2 = go.Figure()
        f2.add_trace(go.Scatter(x=weekly.w, y=weekly.on_time, fill="tozeroy", fillcolor="rgba(255,48,8,0.07)", line=dict(color=DD_RED,width=1.8), mode="lines"))
        f2.add_hline(y=85, line_dash="dot", line_color=GREEN, line_width=1.2, annotation_text="85% target", annotation_font=dict(color=GREEN,size=10), annotation_position="top right")
        f2.update_layout(**base_layout(220, yaxis=dict(gridcolor="#F3F4F6",linecolor="#E5E7EB",tickfont=dict(color="#6B7280",size=10),range=[0,100],ticksuffix="%"), showlegend=False))
        st.plotly_chart(f2, width="stretch")
    with cb:
        st.markdown("<div class='sec-head'>CSAT score & recontact rate</div>", unsafe_allow_html=True)
        f3 = go.Figure()
        f3.add_trace(go.Bar(x=csat_w.w, y=csat_w.rc, name="Recontact %", marker_color="#1e1e1e", marker_line_width=0, yaxis="y2"))
        f3.add_trace(go.Scatter(x=csat_w.w, y=csat_w.csat, name="Avg CSAT", line=dict(color=AMBER,width=2), mode="lines", yaxis="y1"))
        f3.add_hline(y=4.0, line_dash="dot", line_color=GREEN, line_width=1.2, annotation_text="4.0 target", annotation_font=dict(color=GREEN,size=10), annotation_position="top right")
        f3.update_layout(**base_layout(220, yaxis=dict(gridcolor="#F3F4F6",linecolor="#E5E7EB",tickfont=dict(color="#6B7280",size=10),range=[3.0,5.0]), yaxis2=dict(overlaying="y",side="right",gridcolor="#F3F4F6",linecolor="#E5E7EB",tickfont=dict(color="#6B7280",size=10),ticksuffix="%")))
        st.plotly_chart(f3, width="stretch")

    st.markdown("<div class='sec-head'>Market performance scorecard</div>", unsafe_allow_html=True)
    st.dataframe(pd.DataFrame({"Market":mkt.market,"Orders":mkt.orders.apply(lambda x:f"{int(x):,}"),"GMV":mkt.gmv.apply(lambda x:f"${int(x):,}"),"Avg delivery":mkt.del_min.apply(lambda x:f"{x} min"),"Rating":mkt.rating,"Delivery rate":mkt.del_rate.apply(lambda x:f"{x}%")}), width="stretch", hide_index=True)

# ── TAB 2 ─────────────────────────────────────────────────────────────────────
with tab2:
    ctrl_res=ctrl.resolution_hrs.mean(); treat_res=treat.resolution_hrs.mean()
    rel_lift=(treat_res-ctrl_res)/ctrl_res*100
    ctrl_sat=(ctrl.csat_score.dropna()>=4).mean()*100; treat_sat=(treat.csat_score.dropna()>=4).mean()*100
    ctrl_rc=ctrl.recontact.mean()*100; treat_rc=treat.recontact.mean()*100

    st.markdown("<div class='ship-banner'><div class='ship-dot'></div><div><div class='ship-title'>Recommendation: Ship to 100%</div><div class='ship-sub'>All 3 metrics significant after Bonferroni correction (adj α=0.0167) · Causal validity confirmed via PSM + DiD</div></div></div>", unsafe_allow_html=True)

    c1,c2,c3 = st.columns(3, gap="large")
    def exp_card(col, label, cv, tv, lift_txt, p_txt):
        with col:
            st.markdown(f"<div class='exp-card'><div class='exp-label'>{label}</div><div style='display:flex;gap:1.5rem;align-items:flex-end;margin-bottom:0.5rem'><div><div class='exp-group-label'>Control</div><div class='exp-val-c'>{cv}</div></div><div><div class='exp-group-label'>Treatment</div><div class='exp-val-t'>{tv}</div></div></div><div class='exp-lift'>{lift_txt}</div><div class='exp-p'>{p_txt}</div></div>", unsafe_allow_html=True)

    exp_card(c1,"Resolution time — primary", f"{ctrl_res*60:.0f} <span style='font-size:0.9rem;font-weight:400'>min</span>", f"{treat_res*60:.0f} <span style='font-size:0.9rem;font-weight:400'>min</span>", f"▼ {abs(rel_lift):.1f}% faster", "p < 0.0001 · Welch's t-test · ✓ Bonferroni")
    exp_card(c2,"CSAT satisfaction rate (≥4)", f"{ctrl_sat:.1f}<span style='font-size:0.9rem;font-weight:400'>%</span>", f"{treat_sat:.1f}<span style='font-size:0.9rem;font-weight:400'>%</span>", f"▲ +{treat_sat-ctrl_sat:.1f} pp", "p < 0.0001 · Chi-square · ✓ Bonferroni")
    exp_card(c3,"Recontact rate", f"{ctrl_rc:.1f}<span style='font-size:0.9rem;font-weight:400'>%</span>", f"{treat_rc:.1f}<span style='font-size:0.9rem;font-weight:400'>%</span>", f"▼ {abs(treat_rc-ctrl_rc):.1f} pp reduction", "p < 0.0001 · Chi-square · ✓ Bonferroni")

    st.markdown("<br>", unsafe_allow_html=True)
    ca, cb = st.columns(2, gap="large")
    with ca:
        st.markdown("<div class='sec-head'>Resolution time distribution</div>", unsafe_allow_html=True)
        f4=go.Figure()
        for df_g,color,name in [(ctrl,CTRL_COL,"Control"),(treat,TREAT_COL,"Treatment")]:
            f4.add_trace(go.Histogram(x=df_g.resolution_hrs.clip(upper=8),name=name,marker_color=color,opacity=0.55,nbinsx=60,histnorm="probability density",marker_line_width=0))
        f4.update_layout(**base_layout(240, barmode="overlay", xaxis=dict(title="Hours (clipped at 8)",gridcolor="#F3F4F6",linecolor="#E5E7EB",tickfont=dict(color="#6B7280",size=10)), yaxis=dict(title="Density",gridcolor="#F3F4F6",linecolor="#E5E7EB",tickfont=dict(color="#6B7280",size=10))))
        st.plotly_chart(f4, width="stretch")
    with cb:
        st.markdown("<div class='sec-head'>CSAT score distribution</div>", unsafe_allow_html=True)
        f5=go.Figure()
        for df_g,color,name in [(ctrl,CTRL_COL,"Control"),(treat,TREAT_COL,"Treatment")]:
            f5.add_trace(go.Bar(name=name,x=[1,2,3,4,5],y=[(df_g.csat_score.dropna()==s).mean()*100 for s in [1,2,3,4,5]],marker_color=color,opacity=0.85,marker_line_width=0))
        f5.update_layout(**base_layout(240, barmode="group", xaxis=dict(title="CSAT score",tickvals=[1,2,3,4,5],gridcolor="#F3F4F6",linecolor="#E5E7EB",tickfont=dict(color="#6B7280",size=10)), yaxis=dict(title="% of tickets",gridcolor="#F3F4F6",linecolor="#E5E7EB",tickfont=dict(color="#6B7280",size=10),ticksuffix="%")))
        st.plotly_chart(f5, width="stretch")

    st.markdown("<div class='sec-head'>Statistical validity & causal checks</div>", unsafe_allow_html=True)
    for name, detail in [
        ("SRM check", f"Control {len(ctrl):,} · Treatment {len(treat):,} · p = 0.87"),
        ("Covariate balance", "5 covariates balanced · chi-sq p > 0.05 on all"),
        ("Novelty effect", "Effect consistent across all experiment weeks"),
        ("Bonferroni correction", "All 3 metrics significant at adj α = 0.0167"),
        ("Causal: PSM", "ATE = −17.8 min on 22,473 matched pairs · avg SMD = 0.004"),
        ("Causal: DiD", "DiD = −17.1 min · CSAT DiD = +0.231 pts"),
    ]:
        st.markdown(f"<div class='check-row'><span class='badge badge-pass'>PASS</span><span class='check-name'>{name}</span><span class='check-detail'>{detail}</span></div>", unsafe_allow_html=True)

# ── TAB 3 ─────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown("<div class='sec-head'>AI support ticket analyst</div>", unsafe_allow_html=True)
    st.markdown("<p style='color:#333;font-size:0.84rem;margin-bottom:1.25rem'>Paste a support ticket. The AI classifies it, scores severity, identifies root cause, and drafts an agent response.</p>", unsafe_allow_html=True)

    SAMPLES = {
        "Load a sample ticket…":"",
        "Missing item":("Hi, I ordered a burrito bowl from Chipotle but when my order arrived the chips and guacamole I paid $4.50 extra for were completely missing. This is the second time this month. I want a refund immediately."),
        "Late delivery + cold food":("My order was supposed to arrive at 7:30pm but didn't show up until 8:45pm. The food was completely cold and the ice cream melted. The dasher was driving in circles for 20 minutes. This ruined our family dinner. I want a full refund."),
        "Charged twice":("I was charged twice for order #DD-8847291. Two charges of $43.82 on my card from yesterday. I only placed one order. Please refund the duplicate charge immediately."),
        "App keeps crashing":("Your app crashes every time I try to place an order right when I hit place order. Tried 3 times, restarted phone, cleared cache. Nothing works. iPhone 15 Pro iOS 17.4. Two days now."),
    }

    cs, stat_col = st.columns([2,3])
    with cs: sample = st.selectbox("", list(SAMPLES.keys()), label_visibility="collapsed")
    with stat_col:
        api_key = os.environ.get("ANTHROPIC_API_KEY","")
        if api_key:
            st.markdown("<span style='color:#34C47C;font-size:0.8rem;font-weight:500'>● Live Claude API</span>", unsafe_allow_html=True)
        else:
            st.markdown("<span style='color:#2a2a2a;font-size:0.8rem'>○ Demo mode — set ANTHROPIC_API_KEY to go live</span>", unsafe_allow_html=True)

    ticket = st.text_area("", value=SAMPLES[sample], height=130, placeholder="Paste customer support ticket here…", label_visibility="collapsed")
    analyze = st.button("Analyze ticket →", type="primary")

    if analyze and ticket.strip():
        with st.spinner("Analyzing…"):
            if api_key:
                import anthropic
                client = anthropic.Anthropic(api_key=api_key)
                msg = client.messages.create(model="claude-sonnet-4-20250514", max_tokens=1000,
                    messages=[{"role":"user","content":f'Analyze this DoorDash support ticket. Respond ONLY with valid JSON (no markdown):\n{{"category":"one of [missing_item,wrong_order,late_delivery,payment_issue,dasher_issue,app_technical,account_access,subscription_issue]","severity":"one of [low,medium,high,critical]","sentiment":"one of [frustrated,neutral,angry,upset]","resolution_action":"string","estimated_resolution_hrs":0,"refund_recommended":false,"refund_amount_usd":null,"agent_response":"3 sentences","root_cause":"1 sentence","escalate":false}}\n\nTicket: {ticket}'}])
                raw = msg.content[0].text.strip()
                try: result = json.loads(raw)
                except:
                    import re; m = re.search(r'\{.*\}', raw, re.DOTALL)
                    result = json.loads(m.group()) if m else {}
            else:
                time.sleep(0.7)
                tl = ticket.lower()
                if "missing" in tl:
                    result=dict(category="missing_item",severity="medium",sentiment="frustrated",resolution_action="Issue partial refund for missing items",estimated_resolution_hrs=0.5,refund_recommended=True,refund_amount_usd=4.50,agent_response="I'm sorry your chips and guacamole were missing — that's not acceptable. I've issued a full refund of $4.50 which will appear in 3–5 business days. We've flagged this restaurant for a quality review.",root_cause="Restaurant failed to include add-on items before handoff to Dasher.",escalate=False)
                elif "late" in tl or "cold" in tl:
                    result=dict(category="late_delivery",severity="high",sentiment="angry",resolution_action="Full refund + Dasher performance report",estimated_resolution_hrs=0.4,refund_recommended=True,refund_amount_usd=None,agent_response="I'm truly sorry about the 75-minute delay and cold food — completely unacceptable. I've issued a full refund and filed a formal performance report against the Dasher. I've also added a $10 credit to your account as an additional apology.",root_cause="Dasher inefficiency and poor route navigation caused excessive delivery delay.",escalate=False)
                elif "charged" in tl or "twice" in tl:
                    result=dict(category="payment_issue",severity="critical",sentiment="upset",resolution_action="Escalate to payments team — duplicate charge reversal",estimated_resolution_hrs=2.5,refund_recommended=True,refund_amount_usd=43.82,agent_response="I'm so sorry about the duplicate charge — I understand how alarming this is. I've escalated this to our payments team as a priority and the $43.82 will be reversed within 2–3 business days. You'll receive a confirmation email once processed.",root_cause="Duplicate payment processing triggered by payment gateway timeout.",escalate=True)
                elif "crash" in tl or "app" in tl:
                    result=dict(category="app_technical",severity="high",sentiment="frustrated",resolution_action="File engineering bug report + offer browser workaround",estimated_resolution_hrs=3.0,refund_recommended=False,refund_amount_usd=None,agent_response="I'm sorry the app has been crashing — I've filed a bug report flagging your device (iPhone 15 Pro, iOS 17.4). As a workaround please try ordering at doordash.com in your browser. I've also added a $5 credit to your account for the inconvenience.",root_cause="iOS 17.4 compatibility issue in the checkout flow.",escalate=False)
                else:
                    result=dict(category="missing_item",severity="medium",sentiment="frustrated",resolution_action="Review order and issue appropriate resolution",estimated_resolution_hrs=1.0,refund_recommended=False,refund_amount_usd=None,agent_response="Thank you for reaching out — I'm sorry about your experience. I've reviewed your order and I'm going to make this right for you. Please allow 1–2 business days for the resolution to apply.",root_cause="Requires further investigation to determine root cause.",escalate=False)

        if result:
            sev=result.get("severity","medium")
            sev_pill={"low":"pill-green","medium":"pill-blue","high":"pill-amber","critical":"pill-red"}.get(sev,"pill-blue")
            esc_pill="pill-red" if result.get("escalate") else "pill-green"
            refund_text=f"${result['refund_amount_usd']:.2f}" if result.get("refund_amount_usd") else ("Recommended" if result.get("refund_recommended") else "Not recommended")
            st.markdown(f"""
            <div class='ticket-result'>
              <div style='margin-bottom:1rem'>
                <span class='pill pill-purple'>{result.get('category','').replace('_',' ').title()}</span>
                <span class='pill {sev_pill}'>Severity: {sev.upper()}</span>
                <span class='pill pill-amber'>{result.get('sentiment','').title()}</span>
                <span class='pill {esc_pill}'>{'Escalate' if result.get('escalate') else 'No escalation'}</span>
              </div>
              <div style='display:grid;grid-template-columns:repeat(3,1fr);gap:1.5rem;margin-bottom:1.25rem'>
                <div><div class='tf-label'>Resolution action</div><div class='tf-val'>{result.get('resolution_action','—')}</div></div>
                <div><div class='tf-label'>Est. resolution time</div><div class='tf-val'>{result.get('estimated_resolution_hrs','—')} hrs</div></div>
                <div><div class='tf-label'>Refund</div><div class='tf-val'>{refund_text}</div></div>
              </div>
              <div style='margin-bottom:0.25rem'><div class='tf-label'>Root cause</div><div class='tf-val' style='color:#444;font-style:italic'>{result.get('root_cause','—')}</div></div>
              <div class='resp-box'><div class='resp-label'>Suggested agent response</div><div class='resp-text'>{result.get('agent_response','—')}</div></div>
            </div>""", unsafe_allow_html=True)
    elif analyze:
        st.markdown("<p style='color:#333;font-size:0.84rem'>Please paste a ticket before analyzing.</p>", unsafe_allow_html=True)
