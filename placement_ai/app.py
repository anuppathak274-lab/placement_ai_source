"""Would You Survive? - live placement-odds demo.

Audience view  : streamlit run app.py                 (QR code points here)
Big-screen view: https://<your-url>/?view=present     (open this on the projector)

Env vars:
    PUBLIC_URL      URL encoded in the QR code on the big screen
    PRESENTER_PIN   PIN that unlocks "clear responses" (controls stay locked if unset)
    PLACEMENT_DB    path of the SQLite file (default data/responses.db)
"""
from __future__ import annotations

import io
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import common as C

st.set_page_config(page_title="Would You Survive? | Placement Odds AI", page_icon="🎯", layout="wide")

GOOD, BAD, ACCENT = "#1D9E75", "#D85A30", "#378ADD"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def get_bundle() -> dict:
    return C.load_bundle()


def show(fig: go.Figure, key: str) -> None:
    """plotly_chart with compatibility across Streamlit versions."""
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10), font=dict(size=14))
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key)


@st.cache_data(show_spinner=False)
def qr_png(url: str) -> bytes:
    import qrcode

    img = qrcode.make(url)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def data_banner(meta: dict) -> None:
    if meta["data_source"] == "synthetic":
        st.warning(
            "**Demo data notice:** this model was trained on *simulated* placement data, so the "
            "numbers illustrate how such a system works, not your real chances.",
            icon="⚠️",
        )


def odds_metrics(p: float, q: float, p0: float | None = None, q0: float | None = None) -> None:
    c1, c2 = st.columns(2)
    c1.metric("Chance of getting placed", f"{p:.0%}", None if p0 is None else f"{(p - p0) * 100:+.1f} pts")
    c2.metric("Chance of a product-company offer", f"{q:.0%}", None if q0 is None else f"{(q - q0) * 100:+.1f} pts")


def impact_chart(df: pd.DataFrame, title: str, key: str) -> None:
    d = df.sort_values("impact_pp")
    colors = [GOOD if v >= 0 else BAD for v in d["impact_pp"]]
    fig = go.Figure(
        go.Bar(
            x=d["impact_pp"],
            y=[f"{l} ({v})" for l, v in zip(d["label"], d["value"])],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.1f}" for v in d["impact_pp"]],
            textposition="outside",
        )
    )
    fig.update_layout(title=title, xaxis_title="Percentage points vs. a typical student", height=380)
    show(fig, key)


def story(df: pd.DataFrame) -> str:
    ups = df[df["impact_pp"] > 0.5].head(2)
    downs = df[df["impact_pp"] < -0.5].sort_values("impact_pp").head(2)
    parts = []
    if len(ups):
        parts.append("**Helping you most:** " + ", ".join(f"{r.label} ({r.impact_pp:+.1f} pts)" for r in ups.itertuples()))
    if len(downs):
        parts.append("**Holding you back:** " + ", ".join(f"{r.label} ({r.impact_pp:+.1f} pts)" for r in downs.itertuples()))
    return "  \n".join(parts) or "You look very close to a typical student on every factor."


# --------------------------------------------------------------------------- #
# Audience view
# --------------------------------------------------------------------------- #
def tab_check(bundle: dict) -> None:
    st.subheader("Tell us about yourself (anonymous, 30 seconds)")
    st.caption("No name, email or roll number is collected.")
    typical = bundle["meta"]["typical"]

    with st.form("profile_form"):
        c1, c2 = st.columns(2)
        branch = c1.selectbox("Branch", C.BRANCHES, index=int(typical["branch_code"]))
        cgpa = c2.slider("CGPA", 5.0, 10.0, float(typical["cgpa"]), 0.1)
        projects = c1.slider("Projects completed", 0, 10, int(typical["projects"]))
        internships = c2.slider("Internships done", 0, 5, int(typical["internships"]))
        coding = c1.slider("Coding practice (hours / week)", 0, 40, int(typical["coding_hours"]))
        comm = c2.slider("Communication skill (honest self-rating, 1-10)", 1, 10, int(typical["communication"]))
        certs = c1.slider("Certifications", 0, 8, int(typical["certifications"]))
        hacks = c2.slider("Hackathons joined", 0, 8, int(typical["hackathons"]))
        submitted = st.form_submit_button("Predict my odds", type="primary")

    if submitted:
        profile = C.clean_profile(
            dict(
                cgpa=cgpa, projects=projects, internships=internships, coding_hours=coding,
                communication=comm, certifications=certs, hackathons=hacks,
                branch_code=C.BRANCHES.index(branch),
            )
        )
        p, q = C.predict_one(bundle, profile)
        st.session_state["profile"] = profile
        # One counted response per browser session so the room's stats aren't skewed.
        if not st.session_state.get("counted"):
            try:
                C.add_response(profile, p, q)
                st.session_state["counted"] = True
                st.toast("Your response is on the big screen!", icon="✅")
            except Exception as e:  # never let a DB hiccup break the audience's experience
                st.info(f"Couldn't add you to the live board ({type(e).__name__}), but your result is below.")

    profile = st.session_state.get("profile")
    if not profile:
        return

    p, q = C.predict_one(bundle, profile)
    st.divider()
    odds_metrics(p, q)
    exp = C.explain(bundle, profile, "placed")
    st.markdown(story(exp))
    impact_chart(exp, "Why you got this score", "impact_user")
    if "shap" in exp.columns:
        with st.expander("Technical view: SHAP values (log-odds)"):
            st.dataframe(exp[["label", "value", "shap"]].rename(columns={"label": "Feature", "value": "Your value", "shap": "SHAP"}),
                         hide_index=True)
    st.info("This is directional insight, **not destiny**. Open the *What-if* tab to see what moves the needle.")


def tab_whatif(bundle: dict) -> None:
    st.subheader("What if you improved?")
    profile = st.session_state.get("profile")
    if not profile:
        st.info("Fill in the first tab to unlock your personal simulator.")
        return

    st.caption("Slide to add effort from today; see how the odds move.")
    c1, c2, c3 = st.columns(3)
    d_proj = c1.slider("+ projects", 0, 5, 0)
    d_int = c2.slider("+ internships", 0, 3, 0)
    d_code = c3.slider("+ coding hrs / week", 0, 20, 0)
    c4, c5, c6 = st.columns(3)
    d_comm = c4.slider("+ communication points", 0, 4, 0)
    d_hack = c5.slider("+ hackathons", 0, 4, 0)
    d_cert = c6.slider("+ certifications", 0, 4, 0)

    new = C.apply_changes(
        profile,
        dict(projects=d_proj, internships=d_int, coding_hours=d_code,
             communication=d_comm, hackathons=d_hack, certifications=d_cert),
    )
    p0, q0 = C.predict_one(bundle, profile)
    p1, q1 = C.predict_one(bundle, new)
    odds_metrics(p1, q1, p0, q0)

    st.markdown("#### Your biggest single levers")
    lv = C.lever_table(bundle, profile)
    fig = px.bar(lv.sort_values("Placement odds (pts)"), x="Placement odds (pts)", y="Improvement",
                 orientation="h", color_discrete_sequence=[ACCENT], height=320)
    show(fig, "levers")
    st.caption("CGPA is not a slider: it can't be changed overnight, so the simulator focuses on what you control now.")


def tab_model(bundle: dict) -> None:
    meta, fair = bundle["meta"], bundle["fairness"]
    st.subheader("How the model works")
    data_banner(meta)
    st.write(
        f"**Model:** {meta['model_name']} · **Training rows:** {meta['n_rows']:,} · "
        f"**Data:** {meta['data_source']}"
    )
    st.caption("Monotonic constraints: more projects, internships, practice etc. can never lower the predicted odds, "
               "so the what-if simulator only gives sensible advice.")
    m = meta["metrics"]
    c1, c2 = st.columns(2)
    c1.metric("Placement model AUC", f"{m['placed']['auc_gbm']:.2f}", f"logistic baseline {m['placed']['auc_logreg_baseline']:.2f}", delta_color="off")
    c2.metric("Product-tier model AUC", f"{m['product']['auc_gbm']:.2f}", f"logistic baseline {m['product']['auc_logreg_baseline']:.2f}", delta_color="off")

    imp = meta["importance"]
    d = pd.DataFrame({"Feature": [meta["labels"][f] for f in imp["values"]], "Share (%)": list(imp["values"].values())})
    fig = px.bar(d.sort_values("Share (%)"), x="Share (%)", y="Feature", orientation="h",
                 title=f"What drives predictions ({imp['method']})", color_discrete_sequence=[ACCENT], height=360)
    show(fig, "importance")

    st.markdown("#### Fairness check")
    st.caption("Gender and college tier are never given to the model. We test whether its decisions still differ across them.")
    for col, rep in fair.items():
        tbl = pd.DataFrame(rep["groups"])[["group", "n", "actual_rate", "avg_predicted", "selection_rate"]]
        tbl.columns = ["Group", "Students", "Actual placed", "Avg predicted", "Predicted placed (>=50%)"]
        st.markdown(f"**By {col.replace('_', ' ')}**: disparate-impact ratio **{rep['disparate_impact_ratio']:.2f}** "
                    f"({'⚠️ review' if rep['flag'] else 'within the 0.8 rule of thumb'})")
        st.dataframe(tbl.style.format({"Actual placed": "{:.0%}", "Avg predicted": "{:.0%}", "Predicted placed (>=50%)": "{:.0%}"}),
                     hide_index=True)


def audience_view() -> None:
    bundle = get_bundle()
    st.title("🎯 Would You Survive?")
    st.caption("An AI that estimates placement odds, and shows you what to change.")
    data_banner(bundle["meta"])
    t1, t2, t3 = st.tabs(["1 · Check my odds", "2 · What-if simulator", "3 · How it works"])
    with t1:
        tab_check(bundle)
    with t2:
        tab_whatif(bundle)
    with t3:
        tab_model(bundle)


# --------------------------------------------------------------------------- #
# Big-screen view
# --------------------------------------------------------------------------- #
@st.fragment(run_every=3)
def live_board(bundle: dict) -> None:
    df = C.read_responses()
    n = len(df)
    st.markdown(f"<h1 style='text-align:center;font-size:5rem;margin:0'>{n:,}</h1>"
                "<p style='text-align:center;font-size:1.3rem;margin:0'>students have responded</p>",
                unsafe_allow_html=True)
    if n == 0:
        st.info("Waiting for the first response... scan the QR code!")
        return

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Avg placement odds", f"{df.p_placed.mean():.0%}")
    k2.metric("Avg product-co. odds", f"{df.p_product.mean():.0%}")
    k3.metric("Avg CGPA", f"{df.cgpa.mean():.2f}")
    k4.metric("Avg internships", f"{df.internships.mean():.1f}")
    k5.metric("Avg coding hrs/wk", f"{df.coding_hours.mean():.1f}")

    a, b = st.columns(2)
    with a:
        fig = px.histogram(df, x="p_placed", nbins=20, range_x=[0, 1], color_discrete_sequence=[ACCENT],
                           title="Predicted placement odds across the room", labels={"p_placed": "Predicted odds"})
        fig.add_vline(x=float(df.p_placed.mean()), line_dash="dash", annotation_text="room average")
        fig.update_xaxes(tickformat=".0%")
        show(fig, "board_hist")
    with b:
        sample = df.tail(1500)
        fig = px.scatter(sample, x="cgpa", y="p_placed", color="internships", opacity=0.7,
                         title="Every dot is a student in this room", labels={"p_placed": "Predicted odds", "cgpa": "CGPA"},
                         color_continuous_scale="Viridis")
        fig.update_yaxes(tickformat=".0%", range=[0, 1])
        show(fig, "board_scatter")

    c, d = st.columns(2)
    with c:
        by_branch = df.groupby("branch", as_index=False).agg(avg_odds=("p_placed", "mean"), students=("id", "count"))
        fig = px.bar(by_branch.sort_values("avg_odds"), x="avg_odds", y="branch", orientation="h",
                     text="students", title="Average odds by branch (label = students)",
                     labels={"avg_odds": "Avg predicted odds", "branch": ""}, color_discrete_sequence=[ACCENT])
        fig.update_xaxes(tickformat=".0%", range=[0, 1])
        show(fig, "board_branch")
    with d:
        imp = bundle["meta"]["importance"]["values"]
        di = pd.DataFrame({"Feature": [bundle["meta"]["labels"][f] for f in imp], "Share (%)": list(imp.values())})
        fig = px.bar(di.sort_values("Share (%)"), x="Share (%)", y="Feature", orientation="h",
                     title="What the model cares about", color_discrete_sequence=[GOOD])
        show(fig, "board_importance")


def present_view() -> None:
    bundle = get_bundle()
    st.markdown("<style>header, [data-testid='stSidebar'], footer {visibility:hidden}</style>", unsafe_allow_html=True)
    url = os.environ.get("PUBLIC_URL") or st.session_state.get("public_url", "")

    left, right = st.columns([1, 4])
    with left:
        st.markdown("### Scan & join")
        if url:
            st.image(qr_png(url), caption=url)
        else:
            st.warning("Set PUBLIC_URL (or enter it below) to show the QR code.")
        with st.expander("Presenter controls"):
            if not url:
                st.session_state["public_url"] = st.text_input("Audience URL", key="url_input")
            pin_env = os.environ.get("PRESENTER_PIN")
            if not pin_env:
                st.caption("Set PRESENTER_PIN to enable controls.")
            else:
                pin = st.text_input("PIN", type="password")
                if pin == pin_env:
                    if st.button("Clear all responses"):
                        C.clear_responses()
                        st.success("Cleared.")
    with right:
        live_board(bundle)


# --------------------------------------------------------------------------- #
def main() -> None:
    try:
        get_bundle()
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()
    if st.query_params.get("view") == "present":
        present_view()
    else:
        audience_view()


main()
