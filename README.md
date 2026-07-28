# SleepSense: Sleep Disorder Classification

<div align="center">

![Python](https://img.shields.io/badge/Python-3.12-blue?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5.1-orange?style=flat-square&logo=scikit-learn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-2ea44f?style=flat-square)

**Klasifikasi gangguan tidur (`None` / `Insomnia` / `Sleep Apnea`) berbasis machine learning, dari audit data, preprocessing, hingga rekomendasi model.**

</div>

---

## Daftar Isi

- [Gambaran Proyek](#gambaran-proyek)
- [Dataset](#dataset)
- [Hasil Eksperimen](#hasil-eksperimen)
- [Struktur Folder](#struktur-folder)
- [Cara Menjalankan](#cara-menjalankan)
- [Alur Pipeline](#alur-pipeline)
- [Konfigurasi Eksperimen](#konfigurasi-eksperimen)
- [Catatan Reproduksibilitas](#catatan-reproduksibilitas)
- [Catatan Etika](#catatan-etika)
- [Author](#author)

---

## Gambaran Proyek

Proyek ini membangun pipeline klasifikasi untuk mendeteksi potensi gangguan tidur berdasarkan data gaya hidup dan kondisi fisiologis. Alur kerjanya mengikuti tahapan standar *machine learning*:

```text
Raw Data -> Audit -> Preprocessing -> Feature Engineering ->
Training (KNN / Decision Tree / Naive Bayes) -> Evaluasi -> Rekomendasi Model
```

- **Masalah:** klasifikasi multi-kelas (`None`, `Insomnia`, `Sleep Apnea`)
- **Pendekatan:** *supervised learning* dengan membandingkan tiga algoritma klasifikasi klasik
- **Model terpilih:** **Decision Tree**, karena paling mudah dijelaskan untuk konteks skrining kesehatan

---

## Dataset

| Atribut | Detail |
| :--- | :--- |
| **Sumber** | [Kaggle: Sleep Health and Lifestyle Dataset v1](https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset/versions/1) |
| **Jumlah sampel** | 374 baris |
| **Kolom mentah** | 13 kolom |
| **Kolom setelah preprocessing** | 23 kolom: 22 fitur prediktor + 1 kolom target (`Sleep Disorder`) |
| **Kelas target** | `None` (219), `Insomnia` (77), `Sleep Apnea` (78) |
| **Missing value** | 219 `NaN` di kolom target diisi `'None'` (kelas valid, bukan data hilang) |

22 fitur prediktor terdiri dari 11 fitur dasar (termasuk `Systolic` dan `Diastolic` hasil pemisahan kolom `Blood Pressure`) dan 11 kolom `Occ_*` hasil *One-Hot Encoding* pada `Occupation`.

> **Catatan:** dataset bersifat sintetis. Letakkan file CSV di folder `data/` dengan nama `Sleep_health_and_lifestyle_dataset.csv` sebelum menjalankan script.

---

## Hasil Eksperimen

### Ringkasan Performa Model

| Model | Accuracy | Precision | Recall | F1-Score | Waktu Training |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive Bayes | 0.9333 | 0.9430 | 0.9333 | **0.9349** | ~0.0003 s |
| KNN (k=5) | 0.9333 | 0.9347 | 0.9333 | 0.9337 | ~0.003 s |
| **Decision Tree** (terpilih) | 0.9067 | 0.9129 | 0.9067 | 0.9089 | ~0.004 s |
| Baseline (ZeroR) | 0.5867 | - | - | - | - |

> Evaluasi dilakukan pada test set 75 sampel (split 80/20 stratified, `random_state=42`). F1, Precision, dan Recall memakai rata-rata *weighted*.

<p align="center">
  <img src="docs/comparison_chart.png" alt="Perbandingan metrik evaluasi semua model" width="85%">
</p>

### Confusion Matrix Decision Tree

<p align="center">
  <img src="docs/cm_decision_tree.png" alt="Confusion matrix Decision Tree" width="65%">
</p>

Dari 75 sampel uji, Decision Tree salah memprediksi 7 sampel. Kesalahan paling banyak terjadi antara `Insomnia` dan `Sleep Apnea`, sedangkan kelas `None` hampir selalu terprediksi benar.

### Feature Importance Decision Tree

<p align="center">
  <img src="docs/feature_importance_dt.png" alt="Feature importance Decision Tree" width="75%">
</p>

### Mengapa Decision Tree Dipilih sebagai Model Final?

Decision Tree bukan model dengan akurasi tertinggi, tetapi paling sesuai untuk konteks skrining kesehatan karena:

- **Interpretabilitas tinggi:** setiap jalur keputusan bisa diaudit dan dijelaskan secara eksplisit.
- **Feature importance masuk akal:** `BMI Category` (0.497) dan `Physical Activity Level` (0.256) menjadi prediktor paling dominan, sejalan dengan literatur klinis terkait risiko *Sleep Apnea* dan *Insomnia*.
- ***Trade-off* sepadan:** selisih F1-Score hanya sekitar 2.6% dibanding Naive Bayes, dengan transparansi keputusan yang jauh lebih baik.

---

## Struktur Folder

```text
sleepsense-disorder-classification/
├── data/
│   └── Sleep_health_and_lifestyle_dataset.csv   # Dataset mentah
├── docs/                                        # Grafik untuk README
│   ├── comparison_chart.png
│   ├── cm_decision_tree.png
│   └── feature_importance_dt.png
├── models/                                      # Model terlatih (.joblib)
│   ├── best_model.joblib                        # Decision Tree (model terpilih)
│   ├── model_decision_tree.joblib
│   ├── model_knn.joblib
│   ├── model_naive_bayes.joblib
│   └── scaler_knn.joblib                        # StandardScaler untuk inference KNN
├── notebooks/
│   └── sleep_disorder_classification.ipynb      # Notebook utama end-to-end
├── reports/
│   └── model_comparison.csv                     # Tabel metrik semua model
├── src/                                         # Script Python modular
│   ├── preprocessing.py                         # Load, audit, clean, dan encode dataset
│   ├── feature_selection.py                     # Analisis korelasi dan feature importance
│   ├── train_knn.py                             # Training dan evaluasi KNN
│   ├── train_decision_tree.py                   # Training dan evaluasi Decision Tree
│   ├── train_naive_bayes.py                     # Training dan evaluasi Naive Bayes
│   └── evaluate.py                              # Evaluasi komparatif semua model
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Cara Menjalankan

### Prasyarat

- Python 3.10 atau lebih baru (dikembangkan di Python 3.12)
- `pip` dan Jupyter Notebook atau VS Code (ekstensi Python dan Jupyter)

### 1. Clone Repositori dan Install Dependensi

```bash
git clone https://github.com/ahnafwzz/sleepsense-disorder-classification.git
cd sleepsense-disorder-classification
pip install -r requirements.txt
```

Library yang dipakai: pandas, numpy, scikit-learn, matplotlib, seaborn, joblib, jupyter, dan ipykernel (versi lengkap ada di `requirements.txt`).

### 2. Siapkan Dataset

Dataset sudah ada di folder `data/`. Jika belum, unduh dari [Kaggle (v1)](https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset/versions/1) dan letakkan di `data/Sleep_health_and_lifestyle_dataset.csv`.

### 3a. Jalankan via Notebook (direkomendasikan)

Buka `notebooks/sleep_disorder_classification.ipynb`, pilih kernel Python yang sesuai, lalu klik **Run All**.

### 3b. Jalankan via Script Modular

Semua script memakai *relative path* (`../data/`, `../models/`, `../docs/`), jadi harus dijalankan dari dalam folder `src/`:

```bash
cd src
python preprocessing.py          # Uji pipeline preprocessing
python feature_selection.py      # Analisis fitur (opsional)
python train_knn.py              # Training KNN
python train_decision_tree.py    # Training Decision Tree (simpan best_model)
python train_naive_bayes.py      # Training Naive Bayes
python evaluate.py               # Evaluasi dan perbandingan semua model
```

Model disimpan ke `models/`, grafik ke `docs/`, dan tabel metrik ke `reports/`.

### 4. Contoh Inference

Jalankan dari root repositori:

```python
import joblib
import pandas as pd

model = joblib.load('models/best_model.joblib')

# Siapkan 1 baris data dengan 22 fitur (semua diisi 0), lalu isi nilainya
sample = pd.DataFrame(0, index=[0], columns=model.feature_names_in_)
sample['Gender'] = 0                    # 0 = Male, 1 = Female
sample['Age'] = 35
sample['Sleep Duration'] = 6.5
sample['Quality of Sleep'] = 5
sample['Physical Activity Level'] = 30
sample['Stress Level'] = 7
sample['BMI Category'] = 1              # 0 = Normal, 1 = Overweight, 2 = Obese
sample['Heart Rate'] = 80
sample['Daily Steps'] = 4000
sample['Systolic'] = 130
sample['Diastolic'] = 85
sample['Occ_Software Engineer'] = 1     # kolom Occ_* lain tetap 0

print(f"Prediksi: {model.predict(sample)[0]}")
# Output: 'Insomnia' / 'Sleep Apnea' / 'None'
```

> Untuk inference dengan KNN, muat juga `models/scaler_knn.joblib` dan transformasikan fitur sebelum memanggil `predict()`.

---

## Alur Pipeline

```text
+--------------------------------------------------+
|          RAW DATA (374 baris, 13 kolom)          |
+---------------------+----------------------------+
                      |
              +-------v--------+
              |   DATA AUDIT   |  missing, duplikat,
              |                |  distribusi, outlier
              +-------+--------+
                      |
            +---------v------------------+
            |      PREPROCESSING         |  fillna -> drop ID ->
            |                            |  split BP -> encode ->
            |                            |  OHE Occupation
            +---------+------------------+
                      |
           +----------v-----------+
           |   FEATURE SELECTION  |  22 fitur prediktor
           |   + TRAIN-TEST SPLIT |  80/20 stratified
           +----------+-----------+
                      |
       +--------------+--------------+
       |              |              |
+------v------+ +-----v------+ +----v----------+
|   KNN (k=5) | | Decision   | | Naive Bayes   |
| +StandardSc | | Tree       | | (Gaussian)    |
+------+------+ +-----+------+ +----+----------+
       |              |              |
       +--------------+--------------+
                      |
            +---------v------------------+
            |        EVALUASI            |  Accuracy, Precision,
            |                            |  Recall, F1, CM
            +---------+------------------+
                      |
            +---------v------------------+
            |   best_model.joblib        |  Decision Tree
            |   (interpretable)          |  F1 = 0.9089
            +----------------------------+
```

---

## Konfigurasi Eksperimen

| Aspek | Nilai |
| :--- | :--- |
| **Random seed** | `42`, konsisten di semua model dan split |
| **Train / test split** | 80% / 20% dengan `stratify=y` |
| **KNN** | `n_neighbors=5`, `metric='euclidean'`, `weights='uniform'` + `StandardScaler` |
| **Decision Tree** | `criterion='gini'`, `max_depth=None`, `random_state=42` |
| **Naive Bayes** | `GaussianNB(var_smoothing=1e-9)` |
| **Metrik utama** | F1-Score *weighted* (mengakomodasi sedikit *class imbalance*) |

---

## Catatan Reproduksibilitas

- **`random_state=42`** dipakai di seluruh proses *splitting* dan pelatihan model.
- **Scaler KNN disimpan terpisah** (`models/scaler_knn.joblib`) agar tidak terjadi *data leakage* saat inference.
- **Dataset tidak dimodifikasi.** Seluruh pembersihan dilakukan *in-memory*.
- **Path relatif** dipakai di seluruh kode agar portabel lintas sistem operasi.

---

## Catatan Etika

- Dataset bersifat **sintetis**, sehingga hasil model tidak mewakili kondisi populasi nyata.
- Proyek ini dibuat **hanya untuk pembelajaran**, bukan alat diagnosis medis.
- Prediksi model tidak boleh dijadikan dasar keputusan klinis. Untuk keluhan tidur yang nyata, konsultasikan ke tenaga kesehatan.

---

## Author

**Ahnaf Fawwaz**  
Teknik Informatika, Universitas Dian Nuswantoro (UDINUS)  
GitHub: [@ahnafwzz](https://github.com/ahnafwzz)

Proyek ini dikerjakan sebagai tugas UTS Pembelajaran Mesin di UDINUS.

Dataset oleh [Kaggle](https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset/versions/1).
