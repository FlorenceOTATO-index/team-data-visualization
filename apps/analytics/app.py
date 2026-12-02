"""Model results from validated saved artifacts; no training or GPU required."""
from pathlib import Path

import streamlit as st

import analysis_data as ad
from model import dashboard as ml
from model import impact

ROOT = Path(__file__).resolve().parent
VIEWS = ("Model evaluation", "Model diagnostics", "RF fine-tuning")

st.set_page_config(page_title="US Accidents | Model results", page_icon="📊", layout="wide")
st.markdown(ml.STYLE, unsafe_allow_html=True)
st.markdown("""<style>
html{font-size:17px}
.stApp{background:#ffffff;color:#25313b}
[data-testid="stHeader"]{background:#ffffff}
[data-testid="stMainBlockContainer"]{max-width:1700px}
[data-testid="stMetric"],[class*="st-key-tile-"]{border-color:#d9e0e6;border-radius:12px}
[data-testid="stWidgetLabel"] p{font-size:1rem;font-weight:600}
[data-testid="stCaptionContainer"]{font-size:.9rem;line-height:1.5}
.board-title{font-size:1.5rem;font-weight:650;line-height:1.2;margin:0}
@media(max-width:1100px){
.st-key-evaluation-filters [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:last-child{flex:1 1 100%!important;width:100%!important}
}
@media(max-width:700px){
.board-title{font-size:1.55rem}.block-container{padding-left:1rem;padding-right:1rem}
[role="radiogroup"]{flex-wrap:wrap!important;overflow:visible!important;gap:4px!important}
[role="radiogroup"]>[role="radio"]{flex:1 1 45%;border-radius:6px!important;border:1px solid #d9e0e6!important}
[role="radiogroup"]>[role="radio"][aria-checked="true"]{border-color:#1f4e79!important}
}
</style>""", unsafe_allow_html=True)

# Migrate links from the earlier explanation workspace.
if st.query_params.get("workspace") in ("RF explanations", "RF diagnostics", "Feature impact"):
    if st.query_params.get("workspace") == "Feature impact":
        st.session_state["diagnostic_view"] = "Detection gaps"
    elif st.query_params.get("explanation_view") == "Individual record":
        st.session_state["diagnostic_view"] = "Individual record"
    st.session_state["workspace"] = "Model diagnostics"
    st.query_params["workspace"] = "Model diagnostics"
    st.rerun()

# Remove obsolete focus/ranking controls from previously shared links.
for key in ("model", "metric", "view", "explanation_view"):
    if key in st.query_params:
        del st.query_params[key]
if st.query_params.get("workspace") not in (*VIEWS, None):
    st.query_params["workspace"] = VIEWS[0]
if st.query_params.get("split") == "Chronological test":
    st.session_state[ml.SPLIT] = ml.FROM_FIT
    st.query_params["split"] = "Future-period test"
    st.rerun()
for key in ({ml.SPLIT, ml.MODELS, ml.RECORD, ml.EVALUATION_VIEW, "diagnostic_view"} |
            {key for key in st.session_state if key.startswith("impact_")}):
    if key in st.session_state:
        st.session_state[key] = st.session_state[key]

brand, nav, reload = st.columns([2.5, 4, 1.2], vertical_alignment="center")
with brand:
    st.markdown('<div class="board-title">US Accidents · Model results</div>', unsafe_allow_html=True)
with nav:
    view = st.segmented_control("Workspace", VIEWS, default=None if "workspace" in st.session_state else VIEWS[0], required=True,
                                key="workspace", bind="query-params", label_visibility="collapsed")
with reload:
    if st.button("Reload results", width="stretch", help="Clear cached results after replacing a complete result bundle."):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()


@st.cache_data(show_spinner=False, max_entries=1)
def verify_bundle(signature):
    return ad.verify_manifest(ROOT)


try:
    verify_bundle(tuple((str(p.relative_to(ROOT)), p.stat().st_size, p.stat().st_mtime_ns)
                        for p in sorted((ROOT / "data").rglob("*")) if p.is_file()))
    run = ml.get_run(ROOT)
    if not run.ready:
        ml.unavailable(run, ROOT)
    elif view == VIEWS[0]:
        ml.baseline_view(run, ROOT)
    elif view == "Model diagnostics":
        impact.render(ROOT, ml.get_explain(ROOT, run))
    else:
        ml.tuning_view(run, ROOT)
except (ValueError, FileNotFoundError) as error:
    st.error(f"Results could not be validated: {error}")
    st.caption("Restore the complete result bundle and reload.")
