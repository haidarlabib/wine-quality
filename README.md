# 🍷 Wine Quality Intelligence — Machine Learning Dashboard

**Interactive AI & Analytics Dashboard for White Wine Quality Classification**  
*Powered by Logistic Regression and Streamlit*

---

## 📌 Overview

**Wine Quality Intelligence** is an interactive, portfolio-ready Machine Learning web application deployed using **Streamlit**. It transforms laboratory physicochemical measurements of Portuguese *"Vinho Verde"* white wines into actionable quality predictions using a standardized **Logistic Regression** pipeline.

Designed as an **analytical quality-control screening support tool**, WineSense enables winemakers and laboratory technicians to prioritize high-potential wine batches before conducting formal, labor-intensive sensory tasting panels.

---

## 🎯 Problem Statement & Objective

* **Core Question:** Can objective physicochemical laboratory tests be used to accurately screen and classify whether a white wine is of **Good Quality** or **Not Good Quality**?
* **Classification Target:**
  * **Good Quality (`1`):** Sensory score $\ge 7$ (superior, premium wine)
  * **Not Good Quality (`0`):** Sensory score $< 7$ (standard table wine)
* **Dataset:** 4,898 initial observations $\rightarrow$ **3,961 clean unique observations** (*Cortez et al., 2009*).

---

## 🏛️ 9-Stage Methodology Framework

```text
1. Mengumpulkan Data   → Memperoleh White Wine Dataset (Cortez et al., 2009)
2. Menelaah Data       → Eksplorasi struktur, dtypes, statistik deskriptif, dan sebaran skor asli
3. Memvalidasi Data    → Validasi 12 kolom, 0 missing values, identifikasi 937 baris duplikat
4. Menentukan Objek    → 11 fitur prediktor fisikokimia & target awal quality
5. Membersihkan Data   → Menghapus 937 duplikat (3.961 sampel bersih unik), evaluasi outliers
6. Mengkonstruksi Data → Matriks korelasi, pembentukan X, perancangan StandardScaler
7. Menentukan Label    → Transformasi biner (quality >= 7 -> 1, quality < 7 -> 0)
8. Membangun Model     → Train-Test Split (80/20 terstratifikasi) & training Logistic Regression
9. Mengevaluasi Hasil  → Evaluasi metrik (Akurasi, ROC-AUC, CM) & analisis Odds Ratio
```

---

## 📊 Model Performance Summary (Test Set = 793 Sampel)

| Metrik Evaluasi | Skor | Skor (%) | Konteks & Catatan |
| :--- | :---: | :---: | :--- |
| **Accuracy** | **0.8247** | **82.47%** | Melampaui baseline kelas mayoritas (79.19%) |
| **Precision** | **0.6383** | **63.83%** | 60 TP dari 94 total prediksi Good |
| **Recall** | **0.3636** | **36.36%** | Mendeteksi 60 dari 165 total aktual Good (threshold 0.5) |
| **F1-Score** | **0.4633** | **46.33%** | Harmonic mean pada kelas minoritas |
| **ROC-AUC** | **0.8236** | **82.36%** | Kemampuan pemeringkatan probabilitas sangat kuat |

### Confusion Matrix Breakdown

* **True Negative (TN = 594):** 94.6% wine standar diklasifikasikan dengan benar.
* **False Positive (FP = 34):** Tingkat *false alarm* rendah (hanya 34 sampel).
* **False Negative (FN = 105):** Terlewat akibat threshold default 0.5 pada data *imbalanced*.
* **True Positive (TP = 60):** 60 batch wine berkualitas tinggi terdeteksi akurat.

---

## 🔬 Key Chemical Drivers (Odds Ratios per 1 Standar Deviasi)

* **`residual sugar` ($\beta = +1.0000$, $\text{OR} = 2.7183$):** **+171.8% odds lebih tinggi** per 1 SD (dengan mengontrol densitas).
* **`density` ($\beta = -1.3981$, $\text{OR} = 0.2471$):** **-75.3% odds lebih rendah** per 1 SD (wine lebih ringan dan terfermentasi tuntas lebih disukai).
* **`pH` ($\beta = +0.5251$, $\text{OR} = 1.6906$):** **+69.1% odds lebih tinggi** per 1 SD.
* **`alcohol` ($\beta = +0.4753$, $\text{OR} = 1.6085$):** **+60.9% odds lebih tinggi** per 1 SD.
* **`chlorides` ($\beta = -0.3777$, $\text{OR} = 0.6854$):** **-31.5% odds lebih rendah** per 1 SD.
* **`volatile acidity` ($\beta = -0.2755$, $\text{OR} = 0.7592$):** **-24.1% odds lebih rendah** per 1 SD.

---

## 💻 Fitur Aplikasi Streamlit

1. **🏠 Overview:** Hero banner, KPI cards, problem & solution statement, target biner summary.
2. **🧪 Predict Quality:** Formulir input interaktif 11 parameter fisikokimia dengan preset sampel unggulan, visual result card (Good / Not Good), confidence gauge meter, dan radar profil kimiawi.
3. **📂 Batch Prediction:** Unggah file CSV, validasi skema otomatis, inferensi massal, ringkasan metrik batch, preview tabel, dan tombol unduh hasil (`wine_quality_predictions.csv`). Disediakan juga template CSV contoh.
4. **📊 Model Performance:** Metrik performa kuantitatif, Confusion Matrix resolusi tinggi dengan nilai jelas & colorbar, dan kurva ROC-AUC interaktif dengan Plotly.
5. **🔬 Feature Insights:** Diagram batang horizontal koefisien terstandarisasi, tabel Odds Ratio interaktif yang lebar dan mudah dibaca, serta kartu interpretasi enologi.
6. **📈 Dataset Explorer:** Tabel data interaktif dengan filter (skor kualitas, kategori target, kadar alkohol), histogram & boxplot interaktif, serta matriks korelasi Pearson.

---

## 👤 Identitas Pengembang
* **Nama & NIM:** haidar labib izzakif (202210715174)
* **Program:** Data Science / Machine Learning Deployment
* **Project:** Wine Quality Classification Based on Physicochemical Properties Using Logistic Regression

---

## 📂 Struktur Direktori Proyek

```text
c:\Users\ASUS\Downloads\wine+quality\
│
├── app.py                         # Aplikasi utama Streamlit (multi-page routing)
├── requirements.txt               # Daftar dependensi Python
├── README.md                      # Dokumentasi komprehensif proyek
│
├── model/
│   ├── train_and_export_model.py  # Script training & serialisasi pipeline model
│   ├── wine_quality_pipeline.pkl  # Serialized Pipeline (StandardScaler + LogisticRegression)
│   └── model_metadata.json        # Metadata metrik, koefisien, dan statistik fitur
│
├── data/
│   ├── winequality-white.csv      # Dataset utama White Wine (Cortez et al., 2009)
│   └── sample_batch_test.csv      # Template contoh untuk pengujian batch prediction
│
├── assets/
│   └── style.css                  # Custom CSS (Wine theme palette, KPI cards, typography)
│
├── utils/
│   ├── __init__.py
│   ├── data_loader.py             # Loader data ter-cache & validator DataFrame
│   ├── model_utils.py             # Inference engine (single & batch) & pipeline loader
│   └── visualization.py          # Visualisasi interaktif Plotly (CM, ROC, Bar, Radar, Gauge)
│
├── tests/
│   └── test_inference.py          # Test suite untuk verifikasi pipeline dan validasi skema
│
├── .streamlit/
│   └── config.toml                # Konfigurasi tema dan server Streamlit
│
├── wine_quality_logistic_regression.ipynb # Notebook Jupyter/Colab (9 Tahapan Metodologi)
├── winequality-white.csv          # Dataset CSV mentah
├── winequality-red.csv            # Dataset red wine (referensi)
└── winequality.names              # Dokumentasi dataset asli
```

---

## 🚀 Cara Menjalankan Aplikasi

### 1. Prasyarat & Instalasi
Pastikan Python 3.10+ telah terpasang. Pasang dependensi melalui `pip`:
```bash
pip install -r requirements.txt
```

### 2. Jalankan Aplikasi Streamlit
```bash
streamlit run app.py
```
Aplikasi akan terbuka otomatis di browser pada alamat: `http://localhost:8501`.

### 4. Deployment ke Streamlit Community Cloud
Aplikasi ini sudah dikonfigurasi siap deploy ke **Streamlit Community Cloud**:
1. Masuk ke [share.streamlit.io](https://share.streamlit.io/) dan hubungkan dengan akun GitHub Anda.
2. Klik **"New app"** dan masukkan konfigurasi berikut:
   * **Repository:** `haidarlabib/wine-quality`
   * **Branch:** `main`
   * **Main file path:** `app.py`
3. Klik **"Deploy!"**. Seluruh dependensi akan di-install otomatis dari `requirements.txt`.

---

## 📖 Sitasi & Referensi

```bibtex
@article{cortez2009modeling,
  title={Modeling wine preferences by data mining from physicochemical properties},
  author={Cortez, Paulo and Cerdeira, Antonio and Almeida, Fernando and Matos, Telmo and Reis, Jose},
  journal={Decision Support Systems},
  volume={47},
  number={4},
  pages={547--553},
  year={2009},
  publisher={Elsevier}
}
```
