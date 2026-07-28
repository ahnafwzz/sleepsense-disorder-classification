"""
Evaluasi komparatif semua model klasifikasi.

Input : DataFrame hasil preprocessing (model dilatih ulang dengan split yang sama).
        Sebaiknya dijalankan setelah ketiga script train_*.py
Output: tabel metrik (reports/model_comparison.csv), confusion matrix dan
        bar chart perbandingan (docs/), serta analisis kesalahan prediksi

Output yang dihasilkan:
  - Tabel perbandingan semua metrik (accuracy, precision, recall, F1)
  - Confusion matrix ketiga model dalam satu figure
  - Bar chart perbandingan performa
  - Error analysis: pola kesalahan prediksi model terbaik
"""

import sys
import os
import time
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

sys.path.append(os.path.dirname(__file__))
from preprocessing import load_and_preprocess, pisah_fitur_target

# --- Setup ---
SEED      = 42
TEST_SIZE = 0.2
DATA_PATH = '../data/Sleep_health_and_lifestyle_dataset.csv'
OUT_DIR   = '../models'
DOCS_DIR  = '../docs'

print("=" * 60)
print("  EVALUASI KOMPARATIF KNN vs Decision Tree vs Naive Bayes")
print("=" * 60)

# Load data split harus persis sama seperti waktu training
df = load_and_preprocess(DATA_PATH, verbose=False)
X, y = pisah_fitur_target(df)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
)

# Scaling untuk KNN (harus konsisten dengan training)
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# --- Load atau latih ulang model ---
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(DOCS_DIR, exist_ok=True)
try:
    model_dt  = joblib.load(f'{OUT_DIR}/model_decision_tree.joblib')
    model_knn = joblib.load(f'{OUT_DIR}/model_knn.joblib')
    model_nb  = joblib.load(f'{OUT_DIR}/model_naive_bayes.joblib')
    print("\nModel dimuat dari folder models/")
except FileNotFoundError:
    print("\nModel belum ada, melatih dari awal...")
    model_dt  = DecisionTreeClassifier(random_state=SEED)
    model_knn = KNeighborsClassifier(n_neighbors=5, metric='euclidean')
    model_nb  = GaussianNB()
    model_dt.fit(X_train, y_train)
    model_knn.fit(X_train_sc, y_train)
    model_nb.fit(X_train, y_train)
    joblib.dump(model_dt,  f'{OUT_DIR}/model_decision_tree.joblib')
    joblib.dump(model_knn, f'{OUT_DIR}/model_knn.joblib')
    joblib.dump(model_nb,  f'{OUT_DIR}/model_naive_bayes.joblib')
    joblib.dump(model_dt,  f'{OUT_DIR}/best_model.joblib')

# --- Prediksi ---
y_pred_dt  = model_dt.predict(X_test)
y_pred_knn = model_knn.predict(X_test_sc)
y_pred_nb  = model_nb.predict(X_test)

# --- Hitung metrik semua model ---
def metrik(y_true, y_pred, nama):
    return {
        'Model'    : nama,
        'Accuracy' : round(accuracy_score(y_true, y_pred), 4),
        'Precision': round(precision_score(y_true, y_pred, average='weighted', zero_division=0), 4),
        'Recall'   : round(recall_score(y_true, y_pred, average='weighted', zero_division=0), 4),
        'F1-Score' : round(f1_score(y_true, y_pred, average='weighted', zero_division=0), 4),
    }

df_comp = pd.DataFrame([
    metrik(y_test, y_pred_dt,  'Decision Tree'),
    metrik(y_test, y_pred_knn, 'KNN (k=5)'),
    metrik(y_test, y_pred_nb,  'Naive Bayes'),
]).sort_values('F1-Score', ascending=False).reset_index(drop=True)

print("\n=== TABEL PERBANDINGAN METRIK ===")
print(df_comp.to_string(index=False))

# --- Classification report tiap model ---
for nama, yp in [('Decision Tree', y_pred_dt),
                 ('KNN (k=5)',     y_pred_knn),
                 ('Naive Bayes',   y_pred_nb)]:
    print(f"\n{'='*50}")
    print(f"  {nama}")
    print('='*50)
    print(classification_report(y_test, yp, zero_division=0))

# --- Confusion matrix semua model dalam satu figure ---
kelas = sorted(y.unique())
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, (nama, yp), cmap in zip(
    axes,
    [('Decision Tree', y_pred_dt), ('KNN (k=5)', y_pred_knn), ('Naive Bayes', y_pred_nb)],
    ['Greens', 'Blues', 'Oranges']
):
    cm = confusion_matrix(y_test, yp, labels=kelas)
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap,
                xticklabels=kelas, yticklabels=kelas,
                ax=ax, linewidths=0.5)
    acc = accuracy_score(y_test, yp)
    ax.set_title(f'{nama}\nAcc: {acc:.4f}', fontsize=12, fontweight='bold')
    ax.set_xlabel('Prediksi'); ax.set_ylabel('Aktual')

plt.suptitle('Perbandingan Confusion Matrix Semua Model',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{DOCS_DIR}/confusion_matrix_all.png', dpi=150, bbox_inches='tight')
plt.show()

# --- Narasi per kelas (setelah confusion matrix) ---
print("\n=== ANALISIS PER KELAS ===")
for nama, yp in [('Decision Tree', y_pred_dt),
                 ('KNN (k=5)',     y_pred_knn),
                 ('Naive Bayes',   y_pred_nb)]:
    cm_per = confusion_matrix(y_test, yp, labels=kelas)
    print(f"\n[{nama}]")
    for i, kls in enumerate(kelas):
        tp = cm_per[i, i]
        fn = cm_per[i].sum() - tp
        fp = cm_per[:, i].sum() - tp
        print(f"  {kls:12s} -> TP={tp}, FN={fn} (miss), FP={fp} (false alarm)")

# --- Simpan tabel metrik ---
os.makedirs('../reports', exist_ok=True)
df_comp.to_csv('../reports/model_comparison.csv', index=False)

# --- Bar chart perbandingan metrik ---
metrik_cols = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
model_names = df_comp['Model'].tolist()
x = np.arange(len(model_names))
width = 0.18
colors = ['#27ae60', '#2980b9', '#e74c3c', '#8e44ad']

fig, ax = plt.subplots(figsize=(12, 6))
for i, (col, color) in enumerate(zip(metrik_cols, colors)):
    vals = df_comp[col].values
    bars = ax.bar(x + i * width, vals, width, label=col, color=color, alpha=0.85)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.004,
                f'{val:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(model_names, fontsize=11)
ax.set_ylim(0, 1.15)
ax.set_ylabel('Skor')
ax.set_title('Perbandingan Metrik Evaluasi Semua Model', fontsize=13, fontweight='bold')
ax.legend(fontsize=10, loc='upper center', ncol=4)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(f'{DOCS_DIR}/comparison_chart.png', dpi=150)
plt.show()

# --- Validasi Silang 5-Fold ---
from sklearn.model_selection import cross_val_score, StratifiedKFold

print("\n=== VALIDASI SILANG 5-FOLD (StratifiedKFold) ===")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

X_sc_full = pd.DataFrame(
    StandardScaler().fit_transform(X), columns=X.columns
)

for nama, mdl, X_cv in [
    ('Decision Tree', DecisionTreeClassifier(random_state=SEED),       X),
    ('Naive Bayes',   GaussianNB(),                                    X),
    ('KNN (k=5)',     KNeighborsClassifier(n_neighbors=5,
                                           metric='euclidean'),        X_sc_full),
]:
    scores = cross_val_score(mdl, X_cv, y, cv=cv, scoring='f1_weighted')
    print(f"  {nama:15s} -> F1 mean={scores.mean():.4f}, std={scores.std():.4f} "
          f"| per-fold: {[round(s,4) for s in scores]}")

# --- Error analysis model terbaik ---
# Decision Tree dipilih sebagai best model bukan karena F1 tertinggi,
# tapi karena interpretabilitas — jadi hardcode di sini, bukan ambil iloc[0]
BEST_MODEL_NAMA = 'Decision Tree'
best_nama = BEST_MODEL_NAMA
best_yp   = y_pred_dt

df_err = X_test.copy()
df_err['Aktual']   = y_test.values
df_err['Prediksi'] = best_yp

df_salah = df_err[df_err['Aktual'] != df_err['Prediksi']]

print(f"\n=== ERROR ANALYSIS {best_nama} ===")
print(f"Prediksi salah: {len(df_salah)} / {len(y_test)} ({len(df_salah)/len(y_test)*100:.1f}%)")
print("\nPola kesalahan (Aktual -> Prediksi):")
pola = df_salah.groupby(['Aktual', 'Prediksi']).size().reset_index(name='Jumlah')
print(pola.to_string(index=False))

dt_f1 = df_comp.loc[df_comp['Model'] == 'Decision Tree', 'F1-Score'].values[0]
print(f"\nModel terbaik: {best_nama} (F1={dt_f1:.4f})")
print(f"Catatan: DT dipilih atas dasar interpretabilitas, bukan F1 tertinggi.")
print(f"Disimpan di : {OUT_DIR}/best_model.joblib")
