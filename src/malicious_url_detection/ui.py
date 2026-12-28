"""Visual language of the web app: a dark security console.

Near-black teal, mint, a light grotesque for headlines, a pixel face for verdicts and numbers, and a mosaic in
which every cell stands for real data (one URL character, or a share of the test set). All CSS lives in
``theme.css``. Helpers return HTML rendered with ``st.markdown(..., unsafe_allow_html=True)``.
URLs are always HTML-escaped and never turned into links.
"""

from __future__ import annotations

import base64
import html
import io
import json
import random
from pathlib import Path

import streamlit as st
from PIL import Image

from .preprocessing import CLASSES

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "model"
ASSET_DIR = ROOT / "assets"
THEME_CSS = Path(__file__).with_name("theme.css")

# Fills (marks, tags) and brighter text variants. Both palettes were checked for colour-vision deficiency on the
# dark panel; class colours are always accompanied by the class name.
CLASS_INK = {"benign": "#2FB86A", "defacement": "#D08A12", "phishing": "#EE3F55", "malware": "#7C86F5"}
CLASS_TEXT = {"benign": "#7DF7A6", "defacement": "#FFC04D", "phishing": "#FF6B7A", "malware": "#ABB2FF"}
TAG_TEXT = {"benign": "#04140B", "defacement": "#1A1002", "phishing": "#FFFFFF", "malware": "#080A24"}
TAG_FILL = {"benign": "#5CF08E", "defacement": "#FFB938", "phishing": "#D91F38", "malware": "#8F98FF"}
CLASS_LABEL_ID = {"benign": "AMAN", "defacement": "DEFACEMENT", "phishing": "PHISHING", "malware": "MALWARE"}
CLASS_MEANING = {
    "benign": "URL wajar. Tidak ditemukan pola situs berbahaya.",
    "defacement": "Pola situs yang tampilannya dirusak atau diambil alih peretas, biasanya CMS lama yang tidak diperbarui.",
    "phishing": "Pola halaman tiruan untuk mencuri kata sandi, data kartu, atau akun.",
    "malware": "Pola tautan yang menyebarkan atau mengunduh perangkat lunak berbahaya.",
}
MODEL_INK = {"LSTM": "#19A8B8", "GRU": "#D55181", "Transformer": "#3987E5", "BERT": "#A8A23A"}
SPIN_SYMBOLS = "01#$%&*+=<>/?@[]{}"  # shown while a URL is being "decrypted"
SUPPORT, AGAINST = "#3FA9F5", "#F0803C"  # LIME: pushes towards / away from the verdict

SURFACE, SURFACE_2, LINE, TEXT, TEXT_2 = "#0B1A1E", "#10262B", "#1D3A3F", "#E8F6EF", "#A9C6BD"
MINT, AMBER, NEUTRAL = "#66F59B", "#FFB938", "#5E7F79"
MINT_SCALE = [[0, "#10262B"], [0.5, "#17533F"], [1, "#1F8A55"]]


def inject_css() -> None:
    st.markdown(f"<style>{THEME_CSS.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def esc(text) -> str:
    return html.escape(str(text), quote=True)


def md(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


# ---------------------------------------------------------------- mosaics
def _rgb(color: str) -> tuple[int, int, int]:
    return tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))


def _png_uri(cells: dict[tuple[int, int], tuple], cols: int, rows: int) -> str:
    img = Image.new("RGBA", (cols, rows), (0, 0, 0, 0))
    for xy, color in cells.items():
        img.putpixel(xy, color)
    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _mosaic_html(base: dict, over: dict, cols: int, rows: int, extra: str = "", flat: bool = False) -> str:
    ratio = f"aspect-ratio:{cols}/{rows};"
    return (
        f'<div class="mosaic{" flat" if flat else ""}"><div class="inner" style="position:relative">'
        f'<div class="px" style="{ratio}background-image:url({_png_uri(base, cols, rows)})"></div>'
        f'<div class="px over" style="background-image:url({_png_uri(over, cols, rows)})"></div>{extra}</div></div>'
    )


@st.cache_data(show_spinner=False)
def url_mosaic(cols: int = 104, rows: int = 25, tags: tuple = (), seed: int = 7) -> str:
    """Each cell is one character of a real test-set URL; letters are dark, digits lighter, symbols brightest.

    ``tags`` holds (row, col, class, index): that example URL (all models agreed on it) is pinned there and labelled.
    """
    rng = random.Random(seed)
    examples = load_json(ASSET_DIR / "examples.json") or {}
    agreed = examples.get("agreed", {})
    pool = [u for urls in agreed.values() for u in urls] + [d["text"] for d in examples.get("disputed", [])]
    if not pool:
        return ""
    base, over = {}, {}

    def paint(x: int, y: int, ch: str, tint: str | None) -> None:
        if not 0 <= x < cols:
            return
        jitter = rng.uniform(0.75, 1.2)
        if tint:
            color, alpha = _rgb(tint), 1.0 if not ch.isalpha() else 0.62
        elif ch.isdigit():
            color, alpha = (52, 122, 92), 0.75
        elif ch.isalpha():
            color, alpha = (24 + ord(ch.lower()) % 9 * 3, 62 + ord(ch.lower()) % 9 * 4, 62), 0.6
        else:
            color, alpha = (150, 226, 178), 0.62
        base[(x, y)] = (*color, int(255 * min(1, alpha * jitter)))
        if rng.random() < 0.09:
            over[(x, y)] = (*(_rgb(tint) if tint else (130, 235, 170)), 190)

    pinned: dict[int, list[tuple[int, str, str]]] = {}
    extra = []
    for n, (row, col, cls, i) in enumerate(tags):
        urls = agreed.get(cls, [])
        if not urls:
            continue
        url = urls[i % len(urls)]
        pinned.setdefault(row, []).append((col, url, cls))
        delay = 0.4 + n * 0.28
        style = f"--c:{TAG_FILL[cls]};--on:{TAG_TEXT[cls]};left:{col / cols * 100:.2f}%;animation-delay:{delay:.2f}s;"
        width = min(len(url), cols - col) / cols * 100
        extra.append(f'<span class="hit" style="{style}top:{row / rows * 100:.2f}%;width:{width:.2f}%;height:{100 / rows:.2f}%"></span>'
                     f'<span class="tag" style="{style}top:calc({(row + 1) / rows * 100:.2f}% + 4px)">{CLASS_LABEL_ID[cls]}</span>')
    for y in range(rows):
        x = -rng.randrange(30)
        while x < cols:
            url = rng.choice(pool)
            for k, ch in enumerate(url):
                paint(x + k, y, ch, None)
            x += len(url) + rng.randrange(2, 9)
        for col, url, cls in pinned.get(y, []):
            for k in (-1, len(url)):
                base.pop((col + k, y), None)
            for k, ch in enumerate(url):
                paint(col + k, y, ch, TAG_FILL[cls])
    return _mosaic_html(base, over, cols, rows, "".join(extra))


@st.cache_data(show_spinner=False)
def error_mosaic(error_rate: float, cols: int = 120, rows: int = 12, seed: int = 3) -> str:
    """Waffle of the test set: the share of red cells equals ``error_rate`` (positions are random)."""
    rng = random.Random(seed)
    cells = [(x, y) for y in range(rows) for x in range(cols)]
    wrong = set(rng.sample(cells, round(error_rate * len(cells))))
    base, over = {}, {}
    for xy in cells:
        g = rng.uniform(0.5, 1.0)
        base[xy] = (238, 45, 68, 255) if xy in wrong else (int(26 * g), int(118 * g), int(82 * g), 255)
        if xy not in wrong and rng.random() < 0.07:
            over[xy] = (120, 235, 165, 130)
    return _mosaic_html(base, over, cols, rows, flat=True)


# ---------------------------------------------------------------- page pieces
def hero(title: str, lede_html: str, mosaic: str = "", caption: str = "") -> None:
    md(f'<div class="hero"><h1>{glitch_html(title)}</h1><p>{lede_html}</p></div>{mosaic}'
       + (f'<div class="caption">{esc(caption)}</div>' if caption else ""))


def section(title: str, lede: str | None = None) -> None:
    md(f'<div class="section"><div class="title">{esc(title)}</div>' + (f"<p>{lede}</p>" if lede else "") + "</div>")


def glitch_html(text: str) -> str:
    """Text with two coloured ghost copies that CSS tears apart for a moment (class ``glitch`` in theme.css)."""
    return f'<span class="glitch" data-text="{esc(text)}">{esc(text)}</span>'


def evidence_html(url: str) -> str:
    """The scanned URL, "decrypted" on screen: each character spins through random symbols before it locks in."""
    shown = url[:400]
    step = min(0.05, 1.1 / max(len(shown), 1))
    chars = "".join(
        f'<span class="ch" data-spin="{esc("".join(random.sample(SPIN_SYMBOLS, 5)))}" style="animation-delay:{i * step:.3f}s">{esc(ch)}</span>'
        for i, ch in enumerate(shown)
    )
    return f'<div class="evidence">{chars}{"…" if len(url) > 400 else ""}</div>'


def terminal_html(url: str, done: list, running: str | None = None) -> str:
    """Live log of a scan: one line per finished prediction, plus the model that is working right now."""
    lines = [f'<div><i>$</i> periksa {esc(url[:80])}{"…" if len(url) > 80 else ""}</div>']
    for p in done:
        lines.append(f'<div><i>[ ok ]</i> {DISPLAY_NAMES[p.model]} selesai, {p.latency_ms:.0f} ms '
                     f'<b style="color:{CLASS_TEXT[p.label]}">{CLASS_LABEL_ID[p.label]} {p.confidence * 100:.1f}%</b></div>')
    if running:
        lines.append(f'<div class="run"><i>[ .. ]</i> {DISPLAY_NAMES[running]} sedang membaca URL</div>')
    return '<div class="terminal">' + "".join(lines) + "</div>"


def tag_html(label: str) -> str:
    return f'<span class="tag" style="--c:{TAG_FILL[label]};--on:{TAG_TEXT[label]}">{CLASS_LABEL_ID[label]}</span>'


def bars_html(probabilities: dict[str, float], delay: float = 0.0) -> str:
    rows = []
    for i, (cls, p) in enumerate(sorted(probabilities.items(), key=lambda kv: -kv[1])):
        rows.append(
            f'<div class="bar{" top" if i == 0 else ""}"><span class="name">{esc(CLASS_LABEL_ID.get(cls, cls))}</span>'
            f'<div class="track"><div class="fill" style="--w:{p * 100:.2f}%;--f:{TAG_FILL[cls]};'
            f'animation-delay:{delay + i * 0.08:.2f}s"></div></div><span class="pct">{p * 100:.1f}%</span></div>'
        )
    return "".join(rows)


def lime_html(segments: list[tuple[str, float | None]]) -> str:
    peak = max([abs(w) for _, w in segments if w is not None] + [1e-9])
    parts = []
    for text, weight in segments:
        if weight is None or abs(weight) < 1e-12:
            parts.append(f'<span class="seg">{esc(text)}</span>')
            continue
        color = SUPPORT if weight > 0 else AGAINST
        alpha = 0.1 + 0.55 * min(1.0, abs(weight) / peak)
        parts.append(f'<span class="seg" title="bobot {weight:+.4f}" style="background:rgba({",".join(map(str, _rgb(color)))},{alpha:.2f});'
                     f'border-bottom-color:{color}">{esc(text)}</span>')
    return '<div class="lime">' + "".join(parts) + "</div>"


def weights_html(segments: list[tuple[str, float | None]], limit: int = 8) -> str:
    ranked = sorted([(t, w) for t, w in segments if w], key=lambda x: -abs(x[1]))[:limit]
    if not ranked:
        return ""
    peak = max(abs(w) for _, w in ranked)
    rows = []
    for text, w in ranked:
        width = 50 * abs(w) / peak
        pos = f"left:50%;width:{width:.1f}%" if w > 0 else f"right:50%;width:{width:.1f}%"
        rows.append(f'<div><span>{esc(text[:28])}</span><span class="w"><span style="{pos};background:{SUPPORT if w > 0 else AGAINST}">'
                    f'</span></span><span class="v">{w:+.3f}</span></div>')
    return '<div class="weights">' + "".join(rows) + "</div>"


def figures_html(items: list[tuple[str, str, str]], quiet: bool = False) -> str:
    cells = "".join(f'<div class="figure"><div class="k">{esc(k)}</div><div class="v">{esc(v)}</div><div class="s">{esc(s)}</div></div>'
                    for k, v, s in items)
    return f'<div class="figures{" quiet" if quiet else ""}">{cells}</div>'


def table_html(header: list[str], rows: list[list], numeric=frozenset(), best: dict[int, int] | None = None,
               rowhead: bool = True, total_last: bool = False) -> str:
    """HTML table. Cell values are inserted as given (escape them first). ``best`` maps column -> row to highlight."""
    best = best or {}
    head = "".join(f'<th class="{"num" if i in numeric else ""}">{esc(h)}</th>' for i, h in enumerate(header))
    body = []
    for r, row in enumerate(rows):
        cells = []
        for c, value in enumerate(row):
            classes = []
            if c in numeric:
                classes.append("num")
            if c == 0 and rowhead:
                classes.append("rowhead")
            if best.get(c) == r:
                classes.append("best")
            cells.append(f'<td class="{" ".join(classes)}">{value}</td>')
        cls = ' class="total"' if total_last and r == len(rows) - 1 else ""
        body.append(f"<tr{cls}>" + "".join(cells) + "</tr>")
    return (f'<div class="tablewrap"><table class="grid"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def footer() -> None:
    md(
        '<div class="foot">URL hanya dianalisis sebagai teks. Tautan tidak pernah dibuka atau diakses.</div>'
    )


def load_json(path: Path) -> dict | list | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


_AXIS = dict(automargin=True, gridcolor=LINE, linecolor="#2F5A5C", zeroline=False, tickfont=dict(family="Martian Mono", size=10, color=TEXT_2))
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Host Grotesk, sans-serif", color=TEXT_2, size=13),
    margin=dict(l=20, r=24, t=72, b=22),
    xaxis=_AXIS,
    yaxis=_AXIS,
    legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1,
                font=dict(family="Martian Mono", size=10, color=TEXT_2)),
    hoverlabel=dict(font_family="Martian Mono", bgcolor=SURFACE_2, bordercolor="#2F5A5C", font_color=TEXT),
    bargap=0.42,
)


def styled(fig, height: int = 360, title: str | None = None):
    fig.update_layout(**PLOTLY_LAYOUT, height=height)
    fig.update_layout(barcornerradius=4)
    if title:
        fig.update_layout(title=dict(text=title, font=dict(family="Host Grotesk, sans-serif", size=18, color=TEXT), x=0, xref="container", xanchor="left", y=1, yref="container", yanchor="top",
                                     pad=dict(l=20, t=18)))
    return fig


# ---------------------------------------------------------------- model access
from .inference import DISPLAY_NAMES, MODEL_NAMES, URLClassifier  # noqa: E402


def available_models() -> list[str]:
    return [n for n in MODEL_NAMES if (MODEL_DIR / n / f"{n}_config.json").exists()]


@st.cache_resource(show_spinner=False)
def get_classifier(name: str) -> URLClassifier:
    return URLClassifier(name, MODEL_DIR)


def best_model_name() -> str | None:
    rows = load_json(MODEL_DIR / "comparison.json")
    if not rows:
        return None
    best = max(rows, key=lambda r: r["F1 (macro)"])["Model"]
    return {v: k for k, v in DISPLAY_NAMES.items()}.get(best)


def ensemble_scores() -> dict | None:
    """Test-set scores of the four models voting together (written by section 12 of the notebook)."""
    scores = load_json(MODEL_DIR / "ensemble.json")
    return {**scores, "Model": "Gabungan 4 model"} if scores else None


def headline_stats() -> list[tuple[str, str, str]]:
    rows = load_json(MODEL_DIR / "comparison.json") or []
    rows += [r for r in [ensemble_scores()] if r]
    data = load_json(MODEL_DIR / "dataset_summary.json") or {}
    stats = [("Model aktif", f"{len(available_models())}", "LSTM, GRU, Transformer, BERT")]
    if data:
        steps = data["cleaning_steps"]
        stats.append(("URL di dataset", f"{list(steps.values())[-1]:,}", "setelah dibersihkan"))
    if rows:
        best = max(rows, key=lambda r: r["F1 (macro)"])
        stats.append(("Macro-F1 terbaik", f"{best['F1 (macro)']:.3f}", best["Model"]))
        top = max(rows, key=lambda r: r["Accuracy"])
        stats.append(("Akurasi tertinggi", f"{top['Accuracy'] * 100:.2f}%", top["Model"]))
    return stats
