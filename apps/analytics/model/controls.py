"""Direct, chart-local sorting controls; sorting preserves the selected data."""
from functools import partial
import html

import streamlit as st


def _set_order(key, column, ascending):
    st.session_state[key] = (column, ascending)


def sort_buttons(key, choices, default, context=None):
    """One compact ↑ and ↓ button beside each series label. No extra menu."""
    state_key = key if context is None else f"{key}:{context}"
    state = st.session_state.get(state_key, default)
    column, ascending = state if state else (None, None)
    if column not in choices and default:
        column, ascending = default
    with st.container(horizontal=True, gap="small", key=f"sort-{key}"):
        for field, label in choices.items():
            with st.container(horizontal=True, gap="small", vertical_alignment="center", width="content"):
                st.markdown(f"<span class='sort-label'>{html.escape(label)}</span>", unsafe_allow_html=True, width="content")
                for asc, symbol in ((True, "↑"), (False, "↓")):
                    st.button(symbol, key=f"{key}_{field}_{asc}", width=34,
                              type="primary" if column == field and ascending == asc else "secondary",
                              help=f"Sort {label}: {'low to high' if asc else 'high to low'}",
                              on_click=partial(_set_order, state_key, field, asc))
    return column, ascending


def ordered(data, column, ascending, label):
    """Break ties by label so category order is stable across repeated clicks."""
    return data.sort_values([column, label], ascending=[ascending, True], kind="stable")


def kpis(items, compact=False):
    """Readable KPI cards: (label, value, supporting fact), with no hidden ranking rule."""
    cards = "".join("<div class='kpi-card' role='group' aria-label='" + html.escape(str(label), quote=True)
                    + "'><div class='kpi-label'>" + html.escape(str(label)) + "</div><div class='kpi-value'>"
                    + html.escape(str(value)) + "</div><div class='kpi-note'>" + html.escape(str(note)) + "</div></div>"
                    for label, value, note in items)
    st.markdown(f"<div class='kpi-grid {'kpi-compact' if compact else ''}' style='--kpi-count:{len(items)}'>{cards}</div>",
                unsafe_allow_html=True)


def scope(items):
    """One compact, consistently placed data-scope line instead of another KPI row."""
    labels = "".join(f"<span>{html.escape(str(item))}</span>" for item in items)
    st.markdown(f"<div class='scope-line'>{labels}</div>", unsafe_allow_html=True)
