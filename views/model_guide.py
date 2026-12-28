"""Explains how the four models differ: what they read, how they are built, and when to use each."""

import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from malicious_url_detection.inference import DISPLAY_NAMES
from malicious_url_detection.preprocessing import normalize_url
from malicious_url_detection.ui import (
    ASSET_DIR, MODEL_DIR, MODEL_INK, available_models, ensemble_scores, esc, figures_html, get_classifier, hero, load_json, md, section, styled,
    table_html, url_mosaic,
)

ORDER = ["lstm", "gru", "transformer", "bert"]
models = available_models()
configs = {m: load_json(MODEL_DIR / m / f"{m}_config.json") or {} for m in ORDER}
rows = load_json(MODEL_DIR / "comparison.json") or []
by_name = {r["Model"]: r for r in rows}


def params(name: str) -> str:
    p = configs[name].get("parameters")
    return f"{p / 1e6:.1f} jt" if p and p >= 1e6 else (f"{p / 1e3:.0f} rb" if p else "-")


hero(
    "Empat cara membaca sebuah URL.",
    "Keempat model menerima teks URL yang sama, tetapi memecah, mengingat, dan menimbangnya dengan cara berbeda.",
    url_mosaic(rows=11, seed=21),
)
md(figures_html([(DISPLAY_NAMES[m], params(m), "parameter") for m in ORDER], quiet=True))

# ------------------------------------------------------------------ 01 tokens
section("Apa yang sebenarnya dilihat model",
        "Ketik URL apa saja untuk melihat cara tiap model memecahnya.")
with st.container(key="panel-tokens"):
    sample = st.text_input("URL percobaan", value="secure-login.paypa1-verify.com/account/update.php?id=9921", key="guide_url")
text = normalize_url(sample)[:120]

chars = "".join(f'<span class="token" style="animation-delay:{min(i * 0.012, .8):.3f}s">{esc(c)}</span>' for i, c in enumerate(text[:80]))
if len(text) > 80:
    chars += '<span class="token">…</span>'
if "bert" in models:
    pieces = get_classifier("bert").tokenizer.tokenize(text)
    bert_tokens = "".join(
        f'<span class="token{" sub" if p.startswith("##") else ""}" style="animation-delay:{min(i * 0.03, .8):.3f}s">{esc(p)}</span>'
        for i, p in enumerate(pieces)
    )
    bert_foot = ("Kata yang dikenal dari teks bahasa Inggris tetap utuh. Kata asing dipecah menjadi potongan "
                 "bergaris putus-putus (<code>##</code>). Semua huruf diubah menjadi kecil.")
    bert_count = len(pieces)
else:
    bert_tokens, bert_foot, bert_count = "", "Model BERT belum tersedia.", 0
md(
    f'<div class="readers">'
    f'<div class="reader"><div class="token-head">LSTM · GRU · Transformer</div><div class="sub-head">per karakter</div>{chars}'
    f'<div class="count">{len(text)} <span class="label">langkah</span></div>'
    f'<div class="foot-note">Setiap karakter dibaca apa adanya, termasuk angka <code>1</code> di <code>paypa1</code>. '
    f"Tidak ada kata yang \"tidak dikenal\".</div></div>"
    f'<div class="reader"><div class="token-head">BERT</div><div class="sub-head">potongan kata (WordPiece)</div>{bert_tokens}'
    f'<div class="count">{bert_count} <span class="label">token</span></div><div class="foot-note">{bert_foot}</div></div></div>'
)
md('<div class="note" style="margin-top:1rem">Inilah perbedaan paling mendasar. Model karakter melihat ejaan persis, yang berguna '
   "untuk mendeteksi typosquatting seperti <code>paypa1</code>. BERT melihat kata dan sub-kata yang sudah ia pelajari dari "
   "jutaan teks, sehingga lebih cepat memahami kata seperti <code>login</code>, <code>verify</code>, atau <code>update</code>.</div>")

# ------------------------------------------------------------------ 02 architecture
section("Susunan lapisan", "Lapisan hijau adalah inti tiap model, tempat urutan karakter atau token diolah.")


def hp(name: str, key: str, default):
    return configs[name].get("hyperparams", {}).get(key, default)


arch = {
    "lstm": [f"Karakter (maks {configs['lstm'].get('max_len', 200)})", f"Embedding {hp('lstm', 'embed_dim', 64)}",
             f"BiLSTM {hp('lstm', 'hidden_dim', 128)} × {hp('lstm', 'num_layers', 2)}", "Mean + max pooling",
             "Dense 128 · ReLU", "Softmax 4 kelas"],
    "gru": [f"Karakter (maks {configs['gru'].get('max_len', 200)})", f"Embedding {hp('gru', 'embed_dim', 64)}",
            f"BiGRU {hp('gru', 'hidden_dim', 128)} × {hp('gru', 'num_layers', 2)}", "Mean + max pooling",
            "Dense 128 · ReLU", "Softmax 4 kelas"],
    "transformer": ["[CLS] + karakter", f"Embedding {hp('transformer', 'd_model', 128)} + posisi",
                    f"Encoder × {hp('transformer', 'num_layers', 3)} ({hp('transformer', 'nhead', 4)} head)",
                    "Ambil token [CLS]", "LayerNorm", "Softmax 4 kelas"],
    "bert": [f"WordPiece (maks {configs['bert'].get('max_length', 128)})", "Embedding 256 (pretrained)",
             "Encoder × 4 (pretrained)", "Pooler [CLS]", "Dense (fine-tuned)", "Softmax 4 kelas"],
}
cards = []
for name in ORDER:
    layers = []
    for i, layer in enumerate(arch[name]):
        layers.append(f'<div class="layer{" hl" if i == 2 else ""}">{esc(layer)}</div>')
    stack = '<div class="arrow"></div>'.join(layers)
    cards.append(
        f'<div class="stackcard" style="--c:{MODEL_INK[DISPLAY_NAMES[name]]}"><div class="model">{DISPLAY_NAMES[name]}</div>'
        f"{stack}</div>"
    )
md('<div class="stacks">' + "".join(cards) + "</div>")

# ------------------------------------------------------------------ 03 concepts
section("Perbandingan konsep")
aspects = {
    "Cara membaca": ["Karakter, satu per satu", "Karakter, satu per satu", "Karakter, semua sekaligus", "Potongan kata (WordPiece)"],
    "Mekanisme inti": ["Sel memori dengan 3 gerbang (input, forget, output)", "Versi ringkas LSTM: 2 gerbang (reset, update)",
                       "Self-attention: tiap karakter melihat semua karakter lain", "Self-attention + pengetahuan bahasa dari pretraining"],
    "Pengetahuan awal": ["Tidak ada, dilatih dari nol", "Tidak ada, dilatih dari nol", "Tidak ada, dilatih dari nol",
                         "Ya, pretraining pada Wikipedia dan BooksCorpus"],
    "Kekuatan": ["Presisi tertinggi; terbaik untuk malware dan phishing", "Ringan dan hampir menyamai LSTM",
                 "Paralel penuh, inferensi cepat", "Terbaik untuk aman dan defacement; paling cepat konvergen"],
    "Kelemahan": ["Lama dilatih: 33.6 menit, sedangkan BERT 12.4 menit", "Lebih sering salah menandai URL aman sebagai phishing",
                  "Tanpa pretraining butuh data jauh lebih banyak", "Huruf dijadikan kecil; ukuran 16× lebih besar"],
    "Cocok untuk": ["Model tunggal bawaan, sedikit alarm palsu", "Perangkat dengan sumber daya terbatas",
                    "Belum direkomendasikan pada ukuran data ini", "Saat recall dan kalibrasi penting"],
}
table_rows = [[esc(k)] + [esc(v) for v in vals] for k, vals in aspects.items()]
md(table_html(["Aspek", "LSTM", "GRU", "Transformer", "BERT"], table_rows))

# ------------------------------------------------------------------ 04 choosing
section("Jadi, model mana yang dipakai?")
if rows:
    best = max(rows, key=lambda r: r["F1 (macro)"])
    acc = max(rows, key=lambda r: r["Accuracy"])
    small = min(rows, key=lambda r: r["Parameters"])
    md(
        '<div class="pick">'
        f'<div><span>Macro-F1 tunggal tertinggi</span><strong>{esc(best["Model"])}</strong>'
        f'<p>{best["F1 (macro)"]:.4f}. Paling seimbang di keempat kelas dan paling jarang memberi alarm palsu.</p></div>'
        f'<div><span>Akurasi &amp; ROC-AUC tunggal tertinggi</span><strong>{esc(acc["Model"])}</strong>'
        f'<p>{acc["Accuracy"] * 100:.2f}% akurasi. Pretraining membuatnya cepat belajar, cukup 2 epoch.</p></div>'
        f'<div><span>Paling ringan</span><strong>{esc(small["Model"])}</strong>'
        f'<p>{small["Parameters"]:,} parameter. Namun tanpa pretraining akurasinya tertinggal.</p></div>'
        "</div>"
    )
    voted = ensemble_scores()
    proof = (f' Di data uji, akurasinya <b>{voted["Accuracy"] * 100:.2f}%</b> dan macro-F1 <b>{voted["F1 (macro)"]:.4f}</b>, '
             "lebih tinggi dari model tunggal mana pun.") if voted else ""
    md('<div class="note" style="margin-top:1rem">Untuk pemakaian nyata, mode <b>Semua model</b> di halaman Pemindai '
       f"menggabungkan keempatnya (soft voting), sehingga kesalahan satu model bisa dikoreksi oleh tiga model lainnya.{proof}</div>")

# ------------------------------------------------------------------ 05 live speed
section("Uji kecepatan langsung", "Mengukur waktu prediksi tiap model pada 100 URL.")
if st.button("Jalankan uji kecepatan", disabled=not models):
    examples = load_json(ASSET_DIR / "examples.json") or {}
    pool = [u for urls in examples.get("agreed", {}).values() for u in urls] or [text]
    batch = (pool * (100 // len(pool) + 1))[:100]
    results = []
    progress = st.progress(0.0)
    for i, name in enumerate(models):
        clf = get_classifier(name)
        clf.predict_proba(batch[:4])
        t0 = time.perf_counter()
        clf.predict_proba(batch)
        results.append({"Model": DISPLAY_NAMES[name], "ms": (time.perf_counter() - t0) * 1000 / len(batch)})
        progress.progress((i + 1) / len(models))
    progress.empty()
    st.session_state["speed"] = pd.DataFrame(results)

speed = st.session_state.get("speed")
if speed is not None:
    fig = go.Figure(go.Bar(x=speed["ms"], y=speed["Model"], orientation="h", marker_color=[MODEL_INK[m] for m in speed["Model"]],
                           width=0.5, text=[f"{v:.2f} ms" for v in speed["ms"]], textposition="outside", cliponaxis=False))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="ms per URL")
    st.plotly_chart(styled(fig, 280, "Waktu prediksi per URL"), width="stretch")
