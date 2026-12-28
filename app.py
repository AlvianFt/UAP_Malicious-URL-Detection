"""Entry point of the Streamlit app: `pdm run streamlit run app.py`."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402

from malicious_url_detection.loading import boot, inject_css  # noqa: E402

st.set_page_config(
    page_title="Cegat URL: deteksi URL berbahaya",
    page_icon=str(ROOT / "assets" / "icon.png"),
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_css()
boot()

from malicious_url_detection.ui import md  # noqa: E402  (after boot: this import pulls in PyTorch)

pages = [
    st.Page("views/scanner.py", title="Pemindai", default=True),
    st.Page("views/model_guide.py", title="Mengenal Model", url_path="model_guide"),
    st.Page("views/notebook_results.py", title="Hasil Notebook", url_path="notebook_results"),
]
current = st.navigation(pages, position="hidden")

md('<div class="strip">UAP Machine Learning, Lab Informatika UMM</div>')

# floating navigation dock
with st.container(key="dock", horizontal=True, vertical_alignment="center"):
    with st.container(key="dock-brand", width="content"):
        md('<div class="brand"><i class="mark"></i><span>Cegat URL</span></div>')
    for i, page in enumerate(pages):
        state = "on" if page.url_path == current.url_path else "off"
        with st.container(key=f"nav-{state}-{i}", width="content"):
            st.page_link(page)

current.run()
