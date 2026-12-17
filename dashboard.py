"""
Unified Command Center for dc-traffic-linalg-nn
Run with: python -m streamlit run dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(
    page_title="AI Data Center Traffic Optimizer — Command Center",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="auto",
)

from src.real_world_scenarios import render_real_world_tab
from src.visual_3d_campus import render_3d_datacenter_tab, render_campus_wifi_tab
from src.ai_model_showcase import render_ai_model_tab

st.markdown(
    """
    <style>
      div[data-testid="stRadio"] > div[role="radiogroup"] {
        display: flex;
        flex-direction: row;
        flex-wrap: wrap;
        gap: 8px;
        background: #0b1222;
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 6px 10px;
        justify-content: center;
      }
      div[data-testid="stRadio"] label {
        background: #111c33;
        border: 1px solid #1e293b;
        border-radius: 8px;
        padding: 7px 14px !important;
        margin: 0 !important;
        transition: all 0.15s ease;
        cursor: pointer;
      }
      div[data-testid="stRadio"] label:hover { border-color: #38bdf8; }
      div[data-testid="stRadio"] label:has(input:checked) {
        background: linear-gradient(135deg, #0284c7, #06b6d4);
        border-color: #38bdf8;
      }
      div[data-testid="stRadio"] label:has(input:checked) p {
        color: #04101c !important;
        font-weight: 800 !important;
      }
      div[data-testid="stRadio"] label p {
        font-size: 13px !important;
        font-weight: 700 !important;
        color: #e2e8f0 !important;
      }
      div[data-testid="stRadio"] input[type="radio"] { display: none; }
      div[data-testid="stRadio"] label > div:first-child { display: none; }
    </style>
    """,
    unsafe_allow_html=True,
)

PAGES = [
    "🌐 Real-World Dual-NOC",
    "🏢 3D Isometric Data Center",
    "📶 Campus Wi-Fi Demo (Faculty)",
    "🧠 AI Model Showcase",
    "🔬 Core Engine (app.py)",
]

active_page = st.radio(
    "Navigation",
    options=PAGES,
    index=0,
    horizontal=True,
    label_visibility="collapsed",
    key="master_nav_tab",
)

if active_page == PAGES[0]:
    render_real_world_tab()

elif active_page == PAGES[1]:
    render_3d_datacenter_tab()

elif active_page == PAGES[2]:
    render_campus_wifi_tab()

elif active_page == PAGES[3]:
    render_ai_model_tab()

else:
    app_path = ROOT / "app.py"
    if not app_path.exists():
        st.error(f"Could not find `{app_path}`.")
    else:
        _orig_page_config = st.set_page_config
        st.set_page_config = lambda *args, **kwargs: None  # type: ignore[assignment]
        try:
            source = app_path.read_text(encoding="utf-8")
            compiled = compile(source, str(app_path), "exec")
            exec(compiled, {"__name__": "__main__", "__file__": str(app_path)})
        except ModuleNotFoundError as exc:
            st.error(f"Missing Python dependency while launching `app.py`: **`{exc}`**")
            st.info(
                "All four showcase tabs above work immediately without TensorFlow. "
                "Reinstall TensorFlow (or switch to your working venv) to unlock `app.py`'s live Keras replay."
            )
        except Exception as exc:
            st.error(f"Error running `app.py`: {exc}")
            st.exception(exc)
        finally:
            st.set_page_config = _orig_page_config  # type: ignore[assignment]