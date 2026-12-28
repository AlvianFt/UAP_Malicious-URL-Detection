"""Main page: scan one URL or a list of URLs with one model or all four."""

import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from malicious_url_detection.inference import DISPLAY_NAMES, ensemble, explain_with_lime
from malicious_url_detection.preprocessing import CLASSES, normalize_url
from malicious_url_detection.ui import (
    AGAINST, ASSET_DIR, CLASS_INK, CLASS_LABEL_ID, CLASS_MEANING, CLASS_TEXT, SUPPORT, TAG_FILL, available_models, bars_html,
    best_model_name, esc, evidence_html, figures_html, get_classifier, glitch_html, headline_stats, hero, lime_html, load_json,
    md, section, styled, tag_html, terminal_html, url_mosaic, weights_html,
)

MAX_URL_LEN = 2000
MAX_BATCH = 200
ALL = "Semua model"

# (row, column, class, example index): real test URLs that all four models classified correctly
HERO_TAGS = ((2, 8, "phishing", 1), (3, 62, "malware", 0), (7, 30, "defacement", 3), (6, 84, "phishing", 0), (11, 3, "malware", 1),
             (12, 88, "benign", 0))

hero(
    "Periksa tautannya sebelum diklik.",
    "Tempel tautan mencurigakan dari SMS, email, atau grup chat. LSTM, GRU, Transformer, dan BERT membaca teks URL-nya "
    "lalu menggolongkannya. <b>Tautannya tidak pernah dibuka.</b>",
    url_mosaic(tags=HERO_TAGS),
)

models = available_models()
if not models:
    st.error("Belum ada model di folder `model/`. Jalankan notebook di `source_code/` sampai selesai terlebih dahulu.")
    st.stop()


def set_example(url: str, cls: str) -> None:
    st.session_state["url_input"] = url
    st.session_state[f"ex_{cls}"] = st.session_state.get(f"ex_{cls}", 0) + 1


def run_scan(url: str, names: list[str]) -> dict:
    screen, preds = st.empty(), []
    for name in names:
        screen.markdown(terminal_html(url, preds, running=name), unsafe_allow_html=True)
        preds.append(get_classifier(name).predict(url))
    screen.empty()
    return {"url": url, "names": names, "preds": preds, "combined": ensemble(preds) if len(preds) > 1 else preds[0]}


# ------------------------------------------------------------------ the scan box
with st.container(key="scanbox"):
    with st.container(horizontal=True, gap="medium", vertical_alignment="bottom"):
        choice = st.segmented_control("Model", [ALL] + [DISPLAY_NAMES[m] for m in models], default=ALL,
                                      key="examiner", width="content") or ALL
        mode = st.segmented_control("Mode", ["Satu URL", "Banyak URL"], default="Satu URL", key="mode",
                                    width="content") or "Satu URL"
    selected = models if choice == ALL else [m for m in models if DISPLAY_NAMES[m] == choice]

    if mode == "Satu URL":
        with st.form("scan_form", border=False):
            c_in, c_btn = st.columns([4, 1], vertical_alignment="bottom")
            url = c_in.text_input("URL yang diperiksa", key="url_input",
                                  placeholder="tempel URL di sini, misalnya secure-paypal.account-verify.info/login")
            submitted = c_btn.form_submit_button("Pindai", width="stretch")

        agreed = (load_json(ASSET_DIR / "examples.json") or {}).get("agreed", {})
        if agreed:
            with st.container(key="chips", horizontal=True, gap="small", vertical_alignment="center"):
                md('<span class="label" style="margin-right:.4rem">Coba contoh:</span>')
                for cls in CLASSES:
                    urls = agreed.get(cls, [])
                    if urls:
                        pick = urls[st.session_state.get(f"ex_{cls}", 0) % len(urls)]
                        with st.container(key=f"chip-{cls}", width="content"):
                            st.button(CLASS_LABEL_ID[cls].lower(), key=f"exbtn_{cls}", on_click=set_example, args=(pick, cls))
    else:
        raw = st.text_area(f"Daftar URL, satu per baris (maks. {MAX_BATCH})", height=170, key="batch_input",
                           placeholder="google.com/search?q=cuaca\nfree-gift-card.top/claim?id=8812\n…")
        batch_go = st.button("Pindai semua")

# ------------------------------------------------------------------ single URL
if mode == "Satu URL":
    if submitted:
        cleaned = (url or "").strip()
        if not cleaned:
            st.warning("Masukkan sebuah URL terlebih dahulu.")
        elif len(cleaned) > MAX_URL_LEN:
            st.warning(f"URL terlalu panjang (maksimal {MAX_URL_LEN} karakter).")
        elif any(ch.isspace() for ch in cleaned):
            st.warning("URL tidak boleh mengandung spasi. Untuk beberapa URL sekaligus, pilih mode **Banyak URL**.")
        else:
            st.session_state["last_scan"] = run_scan(cleaned, selected)
            st.session_state.pop("lime", None)

    scan = st.session_state.get("last_scan")
    if scan:
        preds, combined = scan["preds"], scan["combined"]
        normalized = normalize_url(scan["url"])

        section("Hasil pemindaian")
        changed = normalized != scan["url"]
        md(evidence_html(scan["url"])
           + (f'<div class="normalized">Yang dibaca model: <b>{esc(normalized)}</b></div>' if changed else ""))

        if len(preds) > 1:
            votes = sum(p.label == combined.label for p in preds)
            dots = "".join(f'<i style="background:{TAG_FILL[p.label]}" title="{DISPLAY_NAMES[p.model]}"></i>' for p in preds)
            who = f"Gabungan {len(preds)} model (rata-rata probabilitas)"
            agree = f'<span><span class="agree">{dots}</span>{votes} dari {len(preds)} model sepakat</span>'
        else:
            who, agree = f"Model {DISPLAY_NAMES[preds[0].model]}", ""
        word = CLASS_LABEL_ID[combined.label]
        # a dangerous verdict keeps glitching, a safe one stays calm
        word_class = ["word"] + ["long"] * (len(word) > 8) + ["danger"] * (combined.label != "benign")
        md(
            f'<div class="verdict frame" style="--c:{CLASS_INK[combined.label]};--ct:{CLASS_TEXT[combined.label]}">'
            f'<div class="left"><div class="label">{esc(who)}</div><div class="{" ".join(word_class)}">{glitch_html(word)}</div>'
            f'<div class="meaning">{esc(CLASS_MEANING[combined.label])}</div>'
            f'<div class="meta"><span><b>{combined.confidence * 100:.1f}%</b>keyakinan</span>'
            f'<span><b>{combined.latency_ms:.0f} ms</b>waktu baca</span>{agree}</div></div>'
            f'<div class="right"><div class="label" style="margin-bottom:.6rem">Probabilitas per kelas</div>'
            f'{bars_html(combined.probabilities, delay=0.5)}</div></div>'
        )
        if combined.confidence < 0.6:
            md('<div class="note warn" style="margin-top:1.2rem"><b>Keyakinan rendah.</b> Model ragu di antara beberapa kelas. '
               "Di data uji, kesalahan jauh lebih sering terjadi pada keyakinan di bawah 60%.</div>")
        if not re.search(r"[/?]", normalized):
            md('<div class="note warn" style="margin-top:1.2rem"><b>Keterbatasan data:</b> URL ini hanya berupa domain tanpa path. '
               "Di dataset latih, 95% URL berbentuk domain saja berlabel phishing, dan halaman depan situs populer "
               "(misalnya <code>google.com</code>) tidak ada di dalamnya.</div>")

        if len(preds) > 1:
            section("Pendapat tiap model", None if votes == len(preds) else
                    "Kartu bergaris putus-putus berarti model itu berbeda pendapat dengan hasil gabungan.")
            cards = []
            for i, p in enumerate(preds):
                cards.append(
                    f'<div class="examiner{"" if p.label == combined.label else " dissent"}">'
                    f'<div class="head"><span class="model">{DISPLAY_NAMES[p.model]}</span><span>{p.latency_ms:.0f} ms</span></div>'
                    f'{tag_html(p.label)}{bars_html(p.probabilities, delay=0.7 + i * 0.1)}</div>'
                )
            md('<div class="examiners">' + "".join(cards) + "</div>")

        section("Bagian URL yang memengaruhi hasil",
                "LIME memotong URL di tanda <code>/ . ? = - _</code>, lalu menyembunyikan potongan secara acak ratusan kali "
                "dan mengamati perubahan keyakinan model.")
        default = best_model_name()
        names = scan["names"]
        c1, c2, c3 = st.columns([1.3, 1.3, 1], vertical_alignment="bottom")
        lime_model = c1.selectbox("Model yang dijelaskan", names, index=names.index(default) if default in names else 0,
                                  format_func=lambda m: DISPLAY_NAMES[m])
        samples = c2.select_slider("Jumlah sampel LIME", [200, 400, 800], value=400,
                                   help="Lebih banyak sampel = penjelasan lebih stabil, tetapi lebih lambat.")
        if c3.button("Jelaskan", width="stretch"):
            with st.spinner("LIME sedang mengacak potongan URL…"):
                segments, label = explain_with_lime(get_classifier(lime_model), scan["url"], num_samples=samples)
            st.session_state["lime"] = {"model": lime_model, "segments": segments, "label": label, "url": scan["url"]}

        lime = st.session_state.get("lime")
        if lime and lime["url"] == scan["url"]:
            md(
                f'<div style="display:flex;gap:.8rem;align-items:center;margin:.6rem 0 .8rem 0"><span class="label">{DISPLAY_NAMES[lime["model"]]} menebak</span>'
                f'{tag_html(lime["label"])}</div>'
                + lime_html(lime["segments"])
                + f'<div class="legend"><span><i style="background:{SUPPORT}"></i>mendukung tebakan (+)</span>'
                f'<span><i style="background:{AGAINST}"></i>melawan tebakan (−)</span></div>'
                + weights_html(lime["segments"])
            )

# ------------------------------------------------------------------ batch
else:
    if batch_go:
        urls = [u.strip() for u in (raw or "").splitlines() if u.strip()][:MAX_BATCH]
        if not urls:
            st.warning("Belum ada URL yang dimasukkan.")
        else:
            with st.spinner(f"Memeriksa {len(urls)} URL…"):
                table = pd.DataFrame({"URL": urls})
                prob_sum = None
                for name in selected:
                    probs = get_classifier(name).predict_proba(urls)
                    table[DISPLAY_NAMES[name]] = [CLASS_LABEL_ID[CLASSES[i]] for i in probs.argmax(1)]
                    prob_sum = probs if prob_sum is None else prob_sum + probs
                mean = prob_sum / len(selected)
                table.insert(1, "Hasil", [CLASS_LABEL_ID[CLASSES[i]] for i in mean.argmax(1)])
                table.insert(2, "Keyakinan", mean.max(1))
            st.session_state["batch"] = table

    table = st.session_state.get("batch")
    if table is not None:
        section("Hasil pemindaian", f"{len(table)} URL diperiksa.")
        counts = table["Hasil"].value_counts().reindex([CLASS_LABEL_ID[c] for c in CLASSES], fill_value=0)
        left, right = st.columns([1, 2.2])
        fig = go.Figure(go.Bar(x=counts.values, y=counts.index, orientation="h", marker_color=[CLASS_INK[c] for c in CLASSES],
                               text=counts.values, textposition="outside", cliponaxis=False))
        fig.update_yaxes(autorange="reversed")
        left.plotly_chart(styled(fig, 300, "Jumlah per kelas"), width="stretch")
        right.dataframe(table, hide_index=True, width="stretch", height=300,
                        column_config={"Keyakinan": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)})
        st.download_button("Unduh hasil (CSV)", table.to_csv(index=False).encode("utf-8"),
                           file_name="hasil_pemindaian_url.csv", mime="text/csv")

# ------------------------------------------------------------------ nothing scanned yet
if not (st.session_state.get("last_scan") if mode == "Satu URL" else st.session_state.get("batch") is not None):
    md('<div style="height:2rem"></div>' + figures_html(headline_stats()))
