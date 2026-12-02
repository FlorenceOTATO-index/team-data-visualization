"""Baseline-model dashboard (DATA230): six binary baseline models on the full dataset.

A separate, read-only Streamlit app (``app.py``, port 8502). It reads the imported binary run
bundle (``data/ml_binary``) and never writes to it. ``data`` loads and cross-checks the files, ``chart_data`` turns them
into the exact rows each chart plots, ``figures`` draws those rows, ``finetune`` holds the (future) Random Forest
fine-tuning data contract and ``pages`` renders the Streamlit pages.
"""
