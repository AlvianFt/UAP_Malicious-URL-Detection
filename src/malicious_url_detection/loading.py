import random
import time
from pathlib import Path

import streamlit as st

THEME_CSS = Path(__file__).with_name("theme.css")
WIPE_COLORS = ("#061013", "#0B1A1E", "#0B1A1E", "#10262B", "#17533F")


def inject_css() -> None:
    st.markdown(f"<style>{THEME_CSS.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def buffer_html(text: str, done: int, total: int) -> str:
    return (f'<div class="buffer"><div class="buffer-text"><span>{text}</span><span>{done}/{total}</span></div>'
            f'<div class="blocks"><i style="width:{done / total * 100:.0f}%"></i></div></div>')


def wipe_html(cols: int = 20, rows: int = 12) -> str:
    rng = random.Random(5)
    cells = "".join(
        f'<i style="background:{rng.choice(WIPE_COLORS)};animation-delay:{0.5 * x / cols + rng.uniform(0, 0.25):.2f}s"></i>'
        for _ in range(rows) for x in range(cols)
    )
    return f'<div class="wipe" style="grid-template-columns:repeat({cols},1fr)" aria-hidden="true">{cells}</div>'


def scroll_to(container_key: str, slot) -> None:
    slot.html(f"<script>document.querySelector('.st-key-{container_key}')?.scrollIntoView({{behavior: 'smooth'}})</script>",
              unsafe_allow_javascript=True)


@st.cache_resource(show_spinner=False)
def _server_state() -> dict:
    return {"ready": False}


def boot() -> None:
    screen = st.empty()
    state = _server_state()
    if state["ready"]:
        return

    def show(text: str, done: int, total: int) -> None:
        screen.markdown(f'<div class="boot"><i class="mark big"></i><div class="boot-name">Cegat URL</div>'
                        f'{buffer_html(text, done, total)}</div>', unsafe_allow_html=True)
        time.sleep(0.1)

    show("Menyiapkan PyTorch", 0, 5)
    from .ui import DISPLAY_NAMES, available_models, get_classifier

    names = available_models()
    for i, name in enumerate(names, start=1):
        show(f"Memuat model {DISPLAY_NAMES[name]}", i, len(names) + 1)
        get_classifier(name)
    state["ready"] = True
    screen.empty()
