"""Results exported by the training notebook: dataset, metrics, curves, confusion matrices, errors."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from malicious_url_detection.inference import DISPLAY_NAMES
from malicious_url_detection.preprocessing import CLASSES
from malicious_url_detection.ui import (
    AMBER, ASSET_DIR, CLASS_INK, CLASS_LABEL_ID, CLASS_TEXT, MINT, MINT_SCALE, MODEL_DIR, MODEL_INK, NEUTRAL, SURFACE, TEXT,
    ensemble_scores, error_mosaic, esc, figures_html, hero, load_json, md, section, styled, table_html,
)

comparison = load_json(MODEL_DIR / "comparison.json")
dataset = load_json(MODEL_DIR / "dataset_summary.json") or {}
if not comparison:
    hero("Belum ada hasil.", "Jalankan notebook di <code>source_code/</code> sampai selesai.")
    st.stop()

names = [n for n in ["lstm", "gru", "transformer", "bert"] if (MODEL_DIR / n / f"{n}_metrics.json").exists()]
metrics = {n: load_json(MODEL_DIR / n / f"{n}_metrics.json") for n in names}
histories = {n: load_json(MODEL_DIR / n / f"{n}_history.json") for n in names}
errors = {n: load_json(MODEL_DIR / n / f"{n}_errors.json") for n in names}
comp = pd.DataFrame(comparison).sort_values("F1 (macro)", ascending=False).reset_index(drop=True)
best = comp.iloc[0]
key_of = {v: k for k, v in DISPLAY_NAMES.items()}
test_size = sum(metrics[names[0]]["per_class"][c]["support"] for c in CLASSES)
fmt = lambda n: f"{n:,}"  # noqa: E731

best_errors = errors[key_of[best["Model"]]]
hero(
    f"{best_errors['correct_count'] if 'correct_count' in best_errors else test_size - best_errors['error_count']:,} "
    f"dari {fmt(test_size)} URL ditebak benar.",
    f"Itu hasil {esc(best['Model'])}, model tunggal dengan macro-F1 tertinggi. Semua URL uji berasal dari situs (domain) yang "
    "<b>tidak pernah dilihat model</b> saat training.",
    error_mosaic(best_errors["error_rate"]),
    f"Merah = URL yang salah ditebak ({best_errors['error_rate'] * 100:.1f}%)",
)
top_acc = comp.loc[comp["Accuracy"].idxmax()]
voted = ensemble_scores()
figures = [("Akurasi gabungan", f"{voted['Accuracy'] * 100:.2f}%", "4 model, soft voting"),
           ("Macro-F1 gabungan", f"{voted['F1 (macro)']:.4f}", "4 model, soft voting")] if voted else []
md(figures_html(figures + [
    ("Akurasi tunggal terbaik", f"{top_acc['Accuracy'] * 100:.2f}%", top_acc["Model"]),
    ("Macro-F1 tunggal terbaik", f"{best['F1 (macro)']:.4f}", best["Model"]),
]))

# ------------------------------------------------------------------ 01 dataset
if dataset:
    section("Dataset dan pembersihan",
            "Dataset Kaggle <i>Malicious URLs</i> menggabungkan lima sumber. Data dibersihkan dulu, lalu dibagi per domain "
            "supaya halaman dari situs yang sama tidak muncul di data latih sekaligus data uji.")
    left = st.container()
    raw_counts = dataset["raw_class_counts"]
    fig = go.Figure(go.Bar(
        x=[CLASS_LABEL_ID[c] for c in CLASSES], y=[raw_counts.get(c, 0) for c in CLASSES], marker_color=[CLASS_INK[c] for c in CLASSES],
        text=[fmt(raw_counts.get(c, 0)) for c in CLASSES], textposition="outside", cliponaxis=False))
    fig.update_yaxes(showticklabels=False, showgrid=False)
    left.plotly_chart(styled(fig, 330, "Distribusi kelas (data mentah)"), width="stretch")

    labels = {"raw rows": "Data mentah", "after dropping empty": "Buang URL kosong",
              "after dropping duplicates": "Buang duplikat (setelah normalisasi)",
              "after dropping conflicting labels": "Buang URL berlabel ganda"}
    steps = list(dataset["cleaning_steps"].items())
    step_rows = [[esc(labels.get(k, k)), fmt(v), "" if i == 0 else (f"−{fmt(steps[i - 1][1] - v)}" if steps[i - 1][1] > v else "0")] for i, (k, v) in enumerate(steps)]
    right_a, right = st.columns(2, gap="medium")
    right_a.markdown(table_html(["Tahap", "Sisa baris", "Dibuang"], step_rows, numeric={1, 2}, rowhead=False), unsafe_allow_html=True)
    split = dataset["split_counts"]
    split_rows = [[f'<span class="swatch" style="background:{CLASS_INK[c]}"></span>{CLASS_LABEL_ID[c]}']
                  + [fmt(split[p][c]) for p in ["train", "validation", "test"]] for c in CLASSES]
    split_rows.append(["TOTAL"] + [fmt(split[p]["total"]) for p in ["train", "validation", "test"]])
    right.markdown(table_html(["Kelas", "Latih", "Validasi", "Uji"], split_rows,
                   numeric={1, 2, 3}, total_last=True), unsafe_allow_html=True)

    prefix = pd.DataFrame(dataset["prefix_rate_percent"]).T.loc[CLASSES]
    fig = go.Figure()
    for col, color, nm in zip(prefix.columns, ["#2FB86A", NEUTRAL], ["diawali http(s)://", "diawali www."]):
        fig.add_bar(x=[CLASS_LABEL_ID[c] for c in prefix.index], y=prefix[col], name=nm, marker_color=color,
                    text=[f"{v:.0f}%" for v in prefix[col]], textposition="outside", cliponaxis=False)
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="% URL", range=[0, 115])
    left2, right2 = st.columns([1.6, 1], gap="medium", vertical_alignment="center")
    left2.plotly_chart(styled(fig, 320, "Awalan URL per kelas"), width="stretch")
    right2.markdown(
        '<div class="note"><b>Mengapa URL dinormalisasi?</b><br>100% URL defacement dan 96% URL malware diawali '
        "<code>http://</code>, sedangkan URL aman hanya 8%. Model bisa menebak <i>sumber data</i>, bukan isi URL. "
        "Karena itu awalan <code>http(s)://</code> dan <code>www.</code> dibuang sebelum training dan saat prediksi di web.</div>",
        unsafe_allow_html=True)

# ------------------------------------------------------------------ 02 metrics
section("Ringkasan metrik")
cols = ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)", "F1 (weighted)", "ROC-AUC (macro)"]
metric_rows, best_cells = [], {}
for i, (_, r) in enumerate(comp.iterrows()):
    metric_rows.append([f'<span class="swatch" style="background:{MODEL_INK[r["Model"]]}"></span>{esc(r["Model"])}']
                       + [f"{r[c]:.4f}" for c in cols] + [fmt(int(r["Parameters"])), f"{r['Train time (min)']:.1f}"])
scores = comp[cols]
if voted:
    metric_rows.append(["Gabungan 4 model"] + [f"{voted[c]:.4f}" for c in cols] + ["", ""])
    scores = pd.concat([scores, pd.DataFrame([voted])[cols]])
for j, c in enumerate(cols, start=1):
    best_cells[j] = int(scores[c].values.argmax())
md(table_html(["Model", "Akurasi", "Presisi", "Recall", "F1 macro", "F1 weighted", "ROC-AUC", "Parameter", "Latih (mnt)"],
              metric_rows, numeric=set(range(1, 9)), best=best_cells, total_last=bool(voted)))
if voted:
    md(f'<div class="note" style="margin-top:1rem"><b>Gabungan 4 model</b> merata-ratakan probabilitas keempat model (soft voting). '
       f"Akurasinya naik dari {top_acc['Accuracy'] * 100:.2f}% menjadi <b>{voted['Accuracy'] * 100:.2f}%</b> dan macro-F1 naik dari "
       f"{best['F1 (macro)']:.4f} menjadi <b>{voted['F1 (macro)']:.4f}</b> dibanding model tunggal terbaik.</div>")

st.write("")
metric_cols = ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"]
metric_label = ["Akurasi", "Presisi (macro)", "Recall (macro)", "F1 (macro)"]
fig = go.Figure()
for _, row in comp.iterrows():
    fig.add_scatter(x=metric_label, y=[row[c] for c in metric_cols], name=row["Model"], mode="markers",
                    marker=dict(size=15, color=MODEL_INK[row["Model"]], line=dict(color=SURFACE, width=2)),
                    hovertemplate="%{x}: %{y:.4f}<extra>" + row["Model"] + "</extra>")
low, high_v = float(comp[metric_cols].values.min()), float(comp[metric_cols].values.max())
fig.update_yaxes(range=[low - 0.02, high_v + 0.02])
fig.update_layout(scattermode="group", scattergap=0.55)  # side by side, so near-equal scores stay visible
c1, c2 = st.columns([1.45, 1], gap="medium")
c1.plotly_chart(styled(fig, 380, "Metrik keseluruhan").update_layout(margin_t=94), width="stretch")  # room for a two-row legend on phones
f1 = pd.DataFrame({DISPLAY_NAMES[n]: {CLASS_LABEL_ID[c]: metrics[n]["per_class"][c]["f1"] for c in CLASSES} for n in names}).T
fig = go.Figure(go.Heatmap(z=f1.values, x=f1.columns, y=f1.index, text=np.round(f1.values, 3), texttemplate="%{text}",
                           colorscale=MINT_SCALE, showscale=False, xgap=3, ygap=3,
                           textfont=dict(family="Martian Mono", size=11, color=TEXT)))
fig.update_yaxes(autorange="reversed", showgrid=False)
fig.update_xaxes(showgrid=False)
c2.plotly_chart(styled(fig, 380, "F1 per kelas"), width="stretch")
weakest = f1.mean().idxmin()
md(f'<div class="note">Kelas tersulit untuk semua model adalah <b>{esc(weakest)}</b> (rata-rata F1 {f1.mean()[weakest]:.3f}). '
   "Recall-nya cukup baik, tetapi presisinya rendah: banyak URL aman ikut ditandai phishing.</div>")

# ------------------------------------------------------------------ 03 training curves
section("Kurva training", "Garis putus-putus menandai epoch terbaik yang disimpan (early stopping pada macro-F1 validasi).")
pick = st.segmented_control("Model", [DISPLAY_NAMES[n] for n in names], default=DISPLAY_NAMES[names[0]], key="curve_model")
h = histories[key_of[pick or DISPLAY_NAMES[names[0]]]]
epochs = list(range(1, len(h["train_loss"]) + 1))
fig = make_subplots(rows=1, cols=3, subplot_titles=("Loss", "Akurasi", "Macro-F1"), horizontal_spacing=0.07)
for i, (tr, va) in enumerate([("train_loss", "val_loss"), ("train_acc", "val_acc"), ("train_f1", "val_f1")], start=1):
    fig.add_scatter(x=epochs, y=h[tr], mode="lines+markers", name="latih", line=dict(color=NEUTRAL, width=2), showlegend=i == 1, row=1, col=i)
    fig.add_scatter(x=epochs, y=h[va], mode="lines+markers", name="validasi", line=dict(color=MINT, width=2), showlegend=i == 1, row=1, col=i)
    fig.add_vline(x=h["best_epoch"], line_dash="dash", line_color=AMBER, row=1, col=i)
fig = styled(fig, 350)
fig.update_annotations(font=dict(family="Host Grotesk", size=15, color=TEXT))
fig.update_xaxes(gridcolor="#1D3A3F", dtick=1)
fig.update_yaxes(gridcolor="#1D3A3F")
fig.update_layout(margin=dict(t=84), legend=dict(y=1.16, x=0, xanchor="left"))
st.plotly_chart(fig, width="stretch")
md(f'<div class="label">Epoch terbaik: {h["best_epoch"]} dari {len(epochs)}</div>')

# ------------------------------------------------------------------ 04 confusion matrix
section("Confusion matrix", "Kotak diagonal adalah tebakan yang benar.")
c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
cm_pick = c1.segmented_control("Model ", [DISPLAY_NAMES[n] for n in names], default=DISPLAY_NAMES[names[0]], key="cm_model")
normalized = c2.toggle("Tampilkan persentase per baris", value=True)
cm_name = key_of[cm_pick or DISPLAY_NAMES[names[0]]]
cm = np.array(metrics[cm_name]["confusion_matrix"], dtype=float)
shown = cm / cm.sum(1, keepdims=True) if normalized else cm
labels = [CLASS_LABEL_ID[c] for c in CLASSES]
fig = go.Figure(go.Heatmap(
    z=shown, x=labels, y=labels, colorscale=MINT_SCALE, showscale=False, xgap=3, ygap=3,
    text=[[f"{v:.1%}" if normalized else fmt(int(v)) for v in row] for row in shown], texttemplate="%{text}",
    textfont=dict(family="Martian Mono", size=12, color=TEXT)))
fig.update_xaxes(title="Tebakan model", showgrid=False, side="top")
fig.update_yaxes(title="Label sebenarnya", autorange="reversed", showgrid=False)
st.plotly_chart(styled(fig, 430), width="stretch")

# ------------------------------------------------------------------ 05 errors
section("Analisis error")
best_key = key_of.get(best["Model"])
er_pick = st.segmented_control("Model  ", [DISPLAY_NAMES[n] for n in names],
                               default=DISPLAY_NAMES[best_key] if best_key in names else DISPLAY_NAMES[names[0]], key="err_model")
er_name = key_of[er_pick or DISPLAY_NAMES[names[0]]]
e = errors[er_name]
md(figures_html([
    ("Jumlah error", fmt(e["error_count"]), f"{e['error_rate'] * 100:.2f}% dari data uji"),
    ("Yakin saat benar", f"{e['confidence_correct']:.3f}", "rata-rata keyakinan"),
    ("Yakin saat salah", f"{e['confidence_incorrect']:.3f}", "rata-rata keyakinan"),
    ("Selisih keyakinan", f"{e['confidence_gap']:.3f}", "makin besar makin baik"),
], quiet=True))
st.write("")
c1, c2 = st.columns([1.5, 1], gap="medium")
pairs = pd.DataFrame(e["confusion_pairs"]).head(6)
if not pairs.empty:
    ylabels = [f"{CLASS_LABEL_ID[t]} → {CLASS_LABEL_ID[p]}" for t, p in zip(pairs["true"], pairs["predicted"])]
    fig = go.Figure(go.Bar(x=pairs["count"], y=ylabels, orientation="h", marker_color=[CLASS_INK[t] for t in pairs["true"]],
                           text=[fmt(int(c)) for c in pairs["count"]], textposition="outside", cliponaxis=False))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, pairs["count"].max() * 1.15])
    c1.plotly_chart(styled(fig, 340, "Kekeliruan terbanyak"), width="stretch")
levels = e["errors_by_confidence"]
level_names = {"low (<0.6)": "rendah <0,6", "medium (0.6-0.8)": "sedang", "high (>=0.8)": "tinggi ≥0,8"}
fig = go.Figure(go.Bar(x=[level_names.get(k, k) for k in levels], y=list(levels.values()), marker_color=["#1F6B4E", "#2A9B66", "#5CD98F"],
                       text=[fmt(v) for v in levels.values()], textposition="outside", cliponaxis=False))
fig.update_yaxes(showticklabels=False, showgrid=False)
c2.plotly_chart(styled(fig, 340, "Error per keyakinan"), width="stretch")

high = levels.get("high (>=0.8)", 0)
top_pair = pairs.iloc[0] if not pairs.empty else None
md(
    f'<div class="note">{esc(er_pick)} salah pada <b>{e["error_rate"] * 100:.2f}%</b> URL uji. '
    + (f"Kekeliruan terbanyak adalah <b>{CLASS_LABEL_ID[top_pair['true']]} → {CLASS_LABEL_ID[top_pair['predicted']]}</b> "
       f"({fmt(int(top_pair['count']))} kasus). " if top_pair is not None else "")
    + f"{high / max(e['error_count'], 1):.0%} error terjadi dengan keyakinan tinggi (≥ 0,8). Artinya banyak kesalahan "
    "bersifat sistematis: pola URL-nya memang mirip kelas lain, atau labelnya sendiri meragukan.</div>"
)
mis_path = MODEL_DIR / er_name / f"{er_name}_misclassified.csv"
if mis_path.exists():
    mis = pd.read_csv(mis_path).head(12)
    mis_rows = [[f'<span class="mono" style="word-break:break-all;color:#E8F6EF;font-size:.78rem">{esc(t[:90])}{"…" if len(t) > 90 else ""}</span>',
                 f'<span style="color:{CLASS_TEXT[a]};font-weight:600">{CLASS_LABEL_ID[a]}</span>',
                 f'<span style="color:{CLASS_TEXT[p]};font-weight:600">{CLASS_LABEL_ID[p]}</span>', f"{c:.3f}"]
                for t, a, p, c in zip(mis["text"], mis["type"], mis["predicted"], mis["confidence"])]
    md('<div class="label" style="margin:1.2rem 0 .5rem 0">Kesalahan dengan keyakinan tertinggi</div>'
       + table_html(["URL (dinormalisasi)", "Label asli", "Tebakan", "Yakin"], mis_rows, numeric={3}, rowhead=False))

# ------------------------------------------------------------------ 06 cost
section("Akurasi vs. biaya", "Model yang lebih besar tidak otomatis lebih baik. Ukuran bulatan menunjukkan jumlah parameter.")
c1, c2 = st.columns([1.3, 1], gap="medium")
fig = go.Figure()
for _, row in comp.iterrows():
    fig.add_scatter(x=[row["Train time (min)"]], y=[row["F1 (macro)"]], mode="markers+text", name=row["Model"], text=[row["Model"]],
                    textposition="top center", textfont=dict(family="Martian Mono", size=11, color=TEXT),
                    marker=dict(size=18 + 46 * row["Parameters"] / comp["Parameters"].max(), color=MODEL_INK[row["Model"]], opacity=.85,
                                line=dict(color=SURFACE, width=2)))
fig.update_layout(showlegend=False)
fig.update_xaxes(title="Lama training (menit, GPU)")
fig.update_yaxes(title="Macro-F1", range=[comp["F1 (macro)"].min() - 0.04, comp["F1 (macro)"].max() + 0.04])
c1.plotly_chart(styled(fig, 360, "F1 vs. lama training"), width="stretch")
fig = go.Figure(go.Bar(x=comp["Model"], y=comp["Parameters"] / 1e6, marker_color=[MODEL_INK[m] for m in comp["Model"]],
                       text=[f"{v / 1e6:.2f} jt" for v in comp["Parameters"]], textposition="outside", cliponaxis=False))
fig.update_yaxes(showticklabels=False, showgrid=False)
c2.plotly_chart(styled(fig, 360, "Jumlah parameter"), width="stretch")

# ------------------------------------------------------------------ 07 figures
images = [("LIME pada data uji", "lime_examples.png"), ("Panjang URL per kelas", "eda_url_length.png"),
          ("Komposisi karakter", "eda_char_composition.png")]
images = [(t, f) for t, f in images if (ASSET_DIR / f).exists()]
if images:
    section("Gambar dari notebook")
    for tab, (_, file) in zip(st.tabs([t for t, _ in images]), images):
        tab.image(str(ASSET_DIR / file), width="stretch")

# ------------------------------------------------------------------ 08 conclusion
section("Kesimpulan")
second = comp.iloc[1]
fast = comp.loc[comp["Train time (min)"].idxmin()]
points = [
    f"<b>Gabungan 4 model</b> memberi akurasi ({voted['Accuracy'] * 100:.2f}%) dan macro-F1 ({voted['F1 (macro)']:.4f}) tertinggi, "
    "di atas semua model tunggal." if voted else "",
    f"<b>{esc(best['Model'])}</b> meraih macro-F1 tertinggi di antara model tunggal ({best['F1 (macro)']:.4f}), hanya {best['F1 (macro)'] - second['F1 (macro)']:.4f} "
    f"di atas <b>{esc(second['Model'])}</b>. Keduanya praktis seimbang.",
    f"<b>{esc(top_acc['Model'])}</b> unggul di akurasi model tunggal ({top_acc['Accuracy'] * 100:.2f}%) dan ROC-AUC, serta paling cepat dilatih "
    f"({fast['Train time (min)']:.1f} menit) berkat pretraining." if top_acc["Model"] == fast["Model"]
    else f"<b>{esc(top_acc['Model'])}</b> unggul di akurasi ({top_acc['Accuracy'] * 100:.2f}%).",
    f"Kelas tersulit untuk semua model adalah <b>{esc(weakest)}</b>, terutama karena URL aman sering dikira phishing.",
    f"Transformer yang dilatih dari nol tertinggal ({comp.set_index('Model').loc['Transformer', 'F1 (macro)']:.4f}), "
    "sedangkan Transformer yang sudah pretrained (BERT) termasuk yang terbaik: yang kurang adalah pretraining, bukan arsitekturnya."
    if "Transformer" in comp["Model"].values else "",
]
md('<div class="note">' + "<br><br>".join(p for p in points if p) + "</div>")
