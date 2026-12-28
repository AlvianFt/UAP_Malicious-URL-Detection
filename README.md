# Deteksi URL Berbahaya

Klasifikasi URL benign, phishing, malware, dan defacement dengan LSTM, GRU, Transformer, dan BERT.

## Daftar Isi

1. [Gambaran Umum](#1-gambaran-umum)
2. [Dataset](#2-dataset)
3. [Arsitektur Model](#3-arsitektur-model)
4. [Perbandingan Performa](#4-perbandingan-performa)
5. [Analisis Kesalahan](#5-analisis-kesalahan)
6. [Perbandingan Model Menyeluruh](#6-perbandingan-model-menyeluruh)
7. [Instalasi](#7-instalasi)
8. [Cara Penggunaan](#8-cara-penggunaan)
9. [Live Demo](#9-live-demo)
10. [Struktur Proyek](#10-struktur-proyek)
11. [Teknologi yang Digunakan](#11-teknologi-yang-digunakan)
12. [Referensi](#12-referensi)
13. [Lisensi](#13-lisensi)
14. [Ringkasan Angka](#14-ringkasan-angka)

## 1. Gambaran Umum

Tautan di SMS atau grup chat bisa mengarah ke login palsu, unduhan berbahaya, atau situs yang sudah diretas. Daftar blokir hanya mengenali tautan yang sudah pernah dilaporkan. Proyek ini mencoba mengenali URL berbahaya dari tulisannya saja, sehingga tautan bisa diperiksa tanpa dibuka.

Tujuan proyek:

- Membandingkan LSTM, GRU, Transformer, dan BERT dengan data yang sama.
- Mencari tahu URL seperti apa yang sering salah ditebak.
- Menyediakan aplikasi web untuk memeriksa URL dengan model tersebut.

URL digolongkan ke dalam empat kelas:

| Kelas | Arti |
|---|---|
| benign | URL aman |
| phishing | Halaman tiruan untuk mencuri data |
| malware | URL yang menyebarkan program berbahaya |
| defacement | Situs yang diretas lalu diubah tampilannya |

Proyek ini dibuat untuk UAP Praktikum Machine Learning, Informatika, Universitas Muhammadiyah Malang.

## 2. Dataset

Sumber data: [Malicious URLs dataset](https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset) dari Kaggle.

| Kelas | Jumlah URL | Persentase |
|---|---:|---:|
| benign | 428.103 | 65,7% |
| defacement | 96.457 | 14,8% |
| phishing | 94.111 | 14,5% |
| malware | 32.520 | 5,0% |
| **Total** | **651.191** | |

Data disiapkan dengan langkah berikut:

1. Menghapus `http(s)://` dan `www.` di awal URL, supaya model tidak menebak hanya dari awalan itu.
2. Membuang duplikat dan URL yang punya dua label berbeda. Tersisa 631.092 URL.
3. Membagi data menjadi 499.660 latih, 59.328 validasi, dan 72.104 uji. Pembagiannya per domain, jadi situs di data uji tidak pernah dilihat model saat pelatihan.
4. Memberi bobot lebih besar pada kelas yang datanya sedikit saat pelatihan.

## 3. Arsitektur Model

| Model | Input | Lapisan utama | Lapisan akhir | Parameter |
|---|---|---|---|---:|
| LSTM | Karakter, maks. 200 | 2 lapis dua arah, 128 unit | Pooling, dense 128, softmax | 679.172 |
| GRU | Karakter, maks. 200 | 2 lapis dua arah, 128 unit | Pooling, dense 128, softmax | 530.692 |
| Transformer | Karakter, maks. 200 | 3 encoder, 4 head | Vektor `[CLS]`, softmax | 461.956 |
| BERT | Potongan kata, maks. 128 | 4 encoder, 4 head | Vektor `[CLS]`, softmax | 11.171.588 |

- **LSTM** membaca URL karakter demi karakter dari dua arah sambil mengingat karakter sebelumnya.
- **GRU** bekerja seperti LSTM, tetapi susunannya lebih ringkas.
- **Transformer** melihat semua karakter sekaligus dan mempelajari hubungannya. Model ini dilatih dari nol.
- **BERT** adalah Transformer yang sudah dilatih dengan teks bahasa Inggris, lalu disesuaikan dengan data URL. Versi yang dipakai adalah [BERT-Mini](https://huggingface.co/google/bert_uncased_L-4_H-256_A-4).

## 4. Perbandingan Performa

Hasil pada 72.104 URL uji. Angka tebal adalah yang terbaik di kolomnya.

| Model | Akurasi | Presisi | Recall | Macro-F1 | Waktu latih |
|---|---:|---:|---:|---:|---:|
| LSTM | 88,19% | 0,8779 | 0,8220 | 0,8422 | 33,6 menit |
| BERT | 88,86% | 0,8436 | **0,8445** | 0,8409 | **12,4 menit** |
| GRU | 86,60% | 0,8526 | 0,8115 | 0,8237 | 38,0 menit |
| Transformer | 80,56% | 0,7782 | 0,7355 | 0,7474 | 17,3 menit |
| Gabungan 4 model | **89,55%** | **0,8917** | 0,8326 | **0,8561** | - |

![Akurasi dan macro-F1 tiap model dan gabungannya](assets/comparison_ensemble.png)

Ukuran utamanya adalah macro-F1, karena data benign jauh lebih banyak dan macro-F1 menilai setiap kelas sama penting.

Untuk meningkatkan akurasi, keempat model digabung dengan *soft voting*: probabilitasnya dirata-rata, lalu kelas dengan nilai tertinggi dipilih. Akurasi dan macro-F1-nya lebih tinggi daripada model tunggal mana pun.

F1 untuk setiap kelas:

| Kelas | LSTM | GRU | Transformer | BERT | Gabungan |
|---|---:|---:|---:|---:|---:|
| benign | 0,920 | 0,909 | 0,867 | 0,930 | 0,930 |
| defacement | 0,854 | 0,851 | 0,788 | 0,895 | 0,875 |
| phishing | 0,722 | 0,673 | 0,548 | 0,711 | 0,744 |
| malware | 0,873 | 0,862 | 0,787 | 0,827 | 0,875 |

## 5. Analisis Kesalahan

Tiga kesalahan yang paling sering terjadi:

| Kelas asli | Ditebak sebagai | LSTM | GRU | Transformer | BERT |
|---|---|---:|---:|---:|---:|
| benign | phishing | 3.011 | 3.822 | 5.300 | 2.602 |
| defacement | benign | 1.923 | 2.056 | 2.445 | 1.111 |
| phishing | benign | 1.572 | 1.706 | 2.619 | 1.535 |
| **Semua kesalahan** | | **8.515** | **9.661** | **14.020** | **8.035** |

| Confusion matrix LSTM | Confusion matrix BERT |
|---|---|
| ![Confusion matrix LSTM](assets/lstm_confusion_matrix.png) | ![Confusion matrix BERT](assets/bert_confusion_matrix.png) |

Penyebab yang terlihat dari contoh yang salah ditebak:

- **Label meragukan.** Sebagian halaman biasa di dataset diberi label phishing.
- **Pola Joomla.** Banyak contoh defacement memakai alamat `index.php?option=com_content`, sehingga situs Joomla yang aman ikut ditebak defacement.
- **Alamat tampak normal.** Situs yang terinfeksi tidak selalu punya tanda bahaya di URL-nya.
- **URL tanpa path.** Alamat seperti `google.com` biasanya ditebak phishing, karena sekitar 95% URL seperti itu di dataset memang phishing.

## 6. Perbandingan Model Menyeluruh

| Model | Kelebihan | Kekurangan | Cocok untuk |
|---|---|---|---|
| LSTM | Macro-F1 dan presisi tertinggi di antara model tunggal | Pelatihannya lama | Pilihan utama jika hanya memakai satu model |
| BERT | Akurasi dan recall tertinggi di antara model tunggal | Ukurannya paling besar | Saat URL berbahaya jangan sampai lolos |
| GRU | Lebih ringan dari LSTM dengan hasil yang tidak jauh berbeda | Pelatihannya paling lama, lebih sering salah menuduh URL aman daripada LSTM | Perangkat dengan memori terbatas |
| Transformer | Ukurannya paling kecil dan prediksinya paling cepat | Nilainya paling rendah | Bahan perbandingan dengan BERT |
| Gabungan 4 model | Akurasi dan macro-F1 tertinggi | Harus menjalankan empat model | Saat ketepatan lebih penting dari kecepatan |

## 7. Instalasi

Yang dibutuhkan: Python 3.12 atau lebih baru, [Git LFS](https://git-lfs.com) untuk mengunduh file model, dan [PDM](https://pdm-project.org).

```bash
git lfs install
git clone https://github.com/AlvianFt/UAP_Malicious-URL-Detection.git
cd UAP_Malicious-URL-Detection
pdm install
```

Tanpa PDM, ganti baris terakhir dengan `pip install -r requirements.txt`.

## 8. Cara Penggunaan

Jalankan aplikasi, lalu buka http://localhost:8501 di browser:

```bash
pdm run streamlit run app.py
```

Tanpa PDM, cukup `streamlit run app.py`. Dataset tidak perlu diunduh karena model yang sudah dilatih tersedia di repo.

| Halaman | Kegunaan |
|---|---|
| Pemindai | Memeriksa satu atau banyak URL dengan satu model atau keempatnya, lengkap dengan alasan tebakannya |
| Mengenal Model | Melihat cara tiap model membaca URL |
| Hasil Notebook | Melihat grafik dan hasil evaluasi |

Untuk melatih ulang model:

1. Unduh `malicious_phish.csv` dari Kaggle dan simpan di folder `data/`.
2. Jalankan `pdm install -G notebook`.
3. Buka dan jalankan notebook di folder `source_code/`.

## 9. Live Demo

Aplikasi bisa dicoba di [cegat-url.streamlit.app](https://cegat-url.streamlit.app).

## 10. Struktur Proyek

```
UAP_Malicious-URL-Detection/
├── app.py                          file utama aplikasi web
├── views/                          halaman web
│   ├── scanner.py                  Pemindai
│   ├── model_guide.py              Mengenal Model
│   └── notebook_results.py         Hasil Notebook
├── src/malicious_url_detection/
│   ├── preprocessing.py            pembersihan URL dan tokenizer
│   ├── models.py                   arsitektur LSTM, GRU, Transformer
│   ├── inference.py                prediksi, gabungan model, LIME
│   ├── ui.py                       komponen tampilan
│   ├── loading.py                  layar loading dan transisi halaman
│   └── theme.css                   gaya tampilan
├── source_code/                    notebook pelatihan
├── model/                          model terlatih dan hasil evaluasi
├── assets/                         gambar grafik
├── tests/                          pengujian
├── pyproject.toml                  daftar paket untuk PDM
└── requirements.txt                daftar paket untuk pip
```

## 11. Teknologi yang Digunakan

| Kebutuhan | Teknologi |
|---|---|
| Model | PyTorch, Hugging Face Transformers |
| Pengolahan data dan evaluasi | pandas, NumPy, scikit-learn |
| Penjelasan prediksi | LIME |
| Grafik | Plotly, Matplotlib, Seaborn |
| Aplikasi web | Streamlit |
| Pengelola paket | PDM |

## 12. Referensi

- sid321axn. *Malicious URLs dataset*. [Kaggle](https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset).
- Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory*.
- Cho, K., et al. (2014). *Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation*.
- Vaswani, A., et al. (2017). *Attention Is All You Need*.
- Devlin, J., et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*.
- Turc, I., et al. (2019). *Well-Read Students Learn Better: On the Importance of Pre-training Compact Models*.
- Ribeiro, M. T., et al. (2016). *"Why Should I Trust You?": Explaining the Predictions of Any Classifier*.

## 13. Lisensi

Kode proyek ini memakai lisensi MIT. Dataset dari Kaggle berlisensi CC0 (domain publik).

## 14. Ringkasan Angka

| Keterangan | Nilai |
|---|---|
| Akurasi terbaik | 89,55% (gabungan 4 model) |
| Macro-F1 terbaik | 0,8561 (gabungan 4 model) |
| Model tunggal terbaik | LSTM, macro-F1 0,8422 |
| Jumlah model | 4 |
| Jumlah kelas | 4 |
| Jumlah data | 651.191 URL |
| Jumlah data uji | 72.104 URL |
