"""Interactive demo: step timeline, confidence, abstention and mistake flags.

Reads the file written by scripts/export_demo.py; needs no GPU, models or data.

    streamlit run demo/app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).resolve().parents[1] / "results" / "demo" / "demo_data.json"
PALETTE = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#76b7b2", "#edc948",
           "#b07aa1", "#ff9da7", "#9c755f", "#bab0ac", "#86bcb6", "#d37295"]
UNSURE = "#d9d9d9"


@st.cache_data
def load(path: str) -> dict:
    return json.loads(Path(path).read_text())


def timeline(rec: dict, verbs: list[str], threshold: float, abstain: bool) -> go.Figure:
    fps = rec["fps"]
    rows = [("True steps", rec["gt"]), ("Model", rec["pred"])]
    if abstain:
        conf, pred_runs, unsure = rec["conf"], rec["pred"], []
        for v, s, e in pred_runs:
            t = s
            while t < e:
                sure = conf[t] >= threshold
                u = t
                while u < e and (conf[u] >= threshold) == sure:
                    u += 1
                unsure.append([v if sure else -2, t, u])
                t = u
        rows.append(("Model, abstaining when unsure", unsure))
    fig = go.Figure()
    shown = set()
    for name, segs in rows:
        for v, s, e in segs:
            if v == -1:
                continue
            label = "not sure" if v == -2 else verbs[v]
            color = UNSURE if v == -2 else PALETTE[v % len(PALETTE)]
            fig.add_trace(go.Bar(
                y=[name], x=[(e - s) / fps], base=[s / fps], orientation="h",
                marker_color=color, name=label, legendgroup=label,
                showlegend=label not in shown,
                hovertemplate=f"{label}<br>%{{base:.1f}}s - {(e / fps):.1f}s<extra></extra>"))
            shown.add(label)
    for sgm in rec["segments"]:
        if sgm["label"] == "mistake":
            fig.add_vrect(x0=sgm["start_s"], x1=sgm["end_s"], fillcolor="red", opacity=0.25,
                          line_width=0)
    fig.update_layout(barmode="overlay", height=260, margin=dict(l=10, r=10, t=30, b=10),
                      xaxis_title="time (s)  ·  red bands = annotated mistakes",
                      yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=-0.35))
    return fig


def confidence_plot(rec: dict, threshold: float) -> go.Figure:
    t = [i / rec["fps"] for i in range(rec["n"])]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=rec["conf"], name="model confidence", line=dict(width=1)))
    fig.add_trace(go.Scatter(x=t, y=rec["tracked"], name="hands tracked (fraction)",
                             line=dict(width=1, dash="dot")))
    fig.add_hline(y=threshold, line_dash="dash", line_color="grey",
                  annotation_text="abstain below", annotation_position="bottom right")
    fig.update_layout(height=230, margin=dict(l=10, r=10, t=10, b=10), yaxis_range=[0, 1.08],
                      xaxis_title="time (s)", legend=dict(orientation="h", y=-0.4))
    return fig


def main() -> None:
    st.set_page_config(page_title="Trustworthy procedure understanding", layout="wide")
    st.title("Trustworthy procedure understanding from hand tracking")
    st.caption("Assembly101 test toys never seen in training. Steps are predicted from 3D hand "
               "poses only (3-seed BiGRU ensemble + order-aware decoding).")
    if not DATA.exists():
        st.error(f"Demo data not found at {DATA}. Run: python scripts/export_demo.py")
        return
    data = load(str(DATA))
    verbs, thr = data["verbs"], data["threshold"]
    recs = sorted(data["recordings"], key=lambda r: -r["acc"])

    with st.sidebar:
        st.header("Recording")
        n_mis = lambda r: sum(sg["label"] == "mistake" for sg in r["segments"])
        only_mis = st.toggle("Show only recordings with mistakes", value=True)
        if only_mis:
            recs = [r for r in recs if n_mis(r) > 0]
        labels = [f"{r['short']}  ·  acc {r['acc']:.0f}%  ·  {n_mis(r)} mistakes" for r in recs]
        st.caption(f"{len(recs)} recordings")
        rec = recs[st.selectbox("Choose a test recording (best first)", range(len(recs)),
                                format_func=lambda i: labels[i])]
        abstain = st.toggle("Abstain when unsure", value=True)
        st.markdown(f"Threshold targets **{data['target_acc']:.0%}** accuracy "
                    f"(chosen on validation toys).")
        st.divider()
        st.caption("Non-commercial research demo using Assembly101 (CC BY-NC 4.0). "
                   "Not affiliated with or endorsed by the dataset authors.")

    c = st.columns(5)
    c[0].metric("Frame accuracy", f"{rec['acc']:.1f}%")
    c[1].metric("F1@25", f"{rec['F1@25']:.1f}")
    c[2].metric("Edit score", f"{rec['edit']:.1f}")
    c[3].metric("Frames answered", f"{rec['answered_pct']:.0f}%")
    c[4].metric("Accuracy when answering",
                "n/a" if rec["answered_acc"] is None else f"{rec['answered_acc']:.1f}%")

    st.subheader("Step timeline")
    st.plotly_chart(timeline(rec, verbs, thr, abstain), width="stretch")
    st.subheader("Confidence and tracking quality")
    st.plotly_chart(confidence_plot(rec, thr), width="stretch")

    st.subheader("Mistake flags")
    seg = pd.DataFrame(rec["segments"])
    if seg.empty:
        st.info("No annotated segments for this recording.")
        return
    seg["action"] = seg["verb"] + " " + seg["this"] + " → " + seg["that"]
    seg["outcome"] = [
        "caught" if l == "mistake" and f else "missed" if l == "mistake"
        else "false alarm" if f and l == "correct" else "" for l, f in zip(seg["label"], seg["flagged"])]
    n_m = int((seg["label"] == "mistake").sum())
    caught = int(((seg["label"] == "mistake") & seg["flagged"]).sum())
    false = int(((seg["label"] == "correct") & seg["flagged"]).sum())
    st.markdown(f"Annotated mistakes: **{n_m}** · caught: **{caught}** · false alarms: **{false}** "
                f"(classifier uses hand motion + model signals only)")
    show = seg[["start_s", "end_s", "action", "label", "type", "p_mistake", "outcome"]].rename(
        columns={"start_s": "start (s)", "end_s": "end (s)", "p_mistake": "P(mistake)"})
    st.dataframe(show.style.format({"start (s)": "{:.1f}", "end (s)": "{:.1f}", "P(mistake)": "{:.2f}"})
                 .background_gradient(subset=["P(mistake)"], cmap="Reds", vmin=0, vmax=1),
                 width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
