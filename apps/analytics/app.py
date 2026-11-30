"""Saved-result analytics; no training, CUDA or raw-data download on app startup."""
from pathlib import Path

import streamlit as st

from model import dashboard as ml
import rapids
import analysis_data as ad

ROOT = Path(__file__).resolve().parent
VIEWS = ("RAPIDS & EDA", "Model evaluation", "RF explanations", "RF fine-tuning")

st.set_page_config(page_title="US Accidents | Analytics", page_icon="📊", layout="wide")
st.markdown(ml.STYLE, unsafe_allow_html=True)
st.markdown("""<style>
.stApp{background:#091321;color:#edf3fb}
[data-testid="stHeader"]{background:#091321}
[data-testid="stToolbar"]{opacity:.7}
[data-testid="stMainBlockContainer"]{max-width:1700px}
[data-testid="stMetric"],[class*="st-key-tile-"]{border-color:#2a3c55;border-radius:12px}
[data-testid="stMetricDelta"]{color:#adc0d7}
.eyebrow{color:#63d8cb;letter-spacing:.13em;font-size:.75rem;font-weight:650;margin-bottom:.2rem}
.board-title{font-size:1.85rem;font-weight:650;line-height:1.2;margin-bottom:.35rem}
.board-sub{color:#adc0d7;font-size:.94rem;max-width:78rem;margin-bottom:.9rem}
.scope{color:#adc0d7;font-size:.86rem;border-left:3px solid #63d8cb;padding:.35rem .75rem;margin:.2rem 0 .8rem}
button[kind="segmented_controlActive"]{border-color:#63d8cb}
@media(max-width:700px){
.board-title{font-size:1.45rem}.block-container{padding-left:1rem;padding-right:1rem}
[role="radiogroup"]{flex-wrap:wrap!important;overflow:visible!important;gap:4px!important}
[role="radiogroup"]>[role="radio"]{flex:1 1 45%;border-radius:6px!important;border:1px solid #2a3c55!important}
[role="radiogroup"]>[role="radio"][aria-checked="true"]{border-color:#63d8cb!important}
}
</style>""", unsafe_allow_html=True)

# Detach stored filters from widget cleanup when visiting another workspace.
for key in (ml.SPLIT, ml.METRIC, ml.MODELS, ml.MODEL, ml.FEATURE, ml.RECORD,
            "r_view", "r_size", "r_task", "r_states", "r_weather", "r_hours", "r_support"):
    if key in st.session_state:
        st.session_state[key] = st.session_state[key]

st.markdown('<div class="eyebrow">DATA230 · EVIDENCE TO DECISIONS</div>'
            '<div class="board-title">US Accidents · Analytics</div>'
            '<div class="board-sub">Explore recorded traffic impact, evaluate future-period model performance, '
            'and inspect where GPU acceleration is useful.</div>', unsafe_allow_html=True)
nav, reload = st.columns([6, 1], vertical_alignment="bottom")
with nav:
    view = st.segmented_control("Workspace", VIEWS, default=VIEWS[0], required=True,
                                key="workspace", bind="query-params", label_visibility="collapsed")
with reload:
    if st.button("Reload results", width="stretch", help="Clear cached results after replacing a complete data bundle."):
        st.cache_data.clear()
        st.rerun()

try:
    @st.cache_data(show_spinner=False, max_entries=1)
    def verify_bundle(signature):
        return ad.verify_manifest(ROOT)

    verify_bundle(tuple((str(p.relative_to(ROOT)), p.stat().st_size, p.stat().st_mtime_ns)
                        for p in sorted((ROOT / "data").rglob("*")) if p.is_file()))
    if view == VIEWS[0]:
        rapids.render(ROOT)
    else:
        run = ml.get_run(ROOT)
        if not run.ready:
            ml.unavailable(run, ROOT)
        elif view == VIEWS[1]:
            ml.baseline_view(run, ROOT)
        elif view == VIEWS[2]:
            ml.explain_view(run, ROOT)
        else:
            ml.tuning_view(run, ROOT)
except (ValueError, FileNotFoundError) as error:
    st.error(f"Results could not be validated: {error}")
    st.caption("Use a complete result folder and reload. The app never substitutes invented values.")
