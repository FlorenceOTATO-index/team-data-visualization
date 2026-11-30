"""Small, chart-local sorting controls; sorting never changes the selected data."""
from functools import partial

import streamlit as st


def _set_order(key, column, ascending):
    st.session_state[key] = (column, ascending)


def sort_buttons(key, choices, default):
    """Offer both directions for every plotted series, with one shared category order."""
    column, ascending = st.session_state.get(key, default)
    if column not in choices:
        column, ascending = default
    direction = "low → high" if ascending else "high → low"
    with st.popover(f"Sort: {choices[column]} · {direction}", width="stretch"):
        st.caption("Reorder the categories by any series. Values and the selected records stay the same.")
        for field, label in choices.items():
            st.markdown(f"**{label}**")
            low, high = st.columns(2)
            for area, asc, text in ((low, True, "↑ Low → high"), (high, False, "↓ High → low")):
                area.button(text, key=f"{key}_{field}_{asc}", width="stretch",
                            disabled=(column == field and ascending == asc),
                            on_click=partial(_set_order, key, field, asc))
    return column, ascending


def ordered(data, column, ascending, label):
    """Use the label to break ties consistently, independent of the previous order."""
    return data.sort_values([column, label], ascending=[ascending, True], kind="stable")
