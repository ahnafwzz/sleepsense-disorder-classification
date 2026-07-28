"""
Training dan evaluasi model KNN.

Input : DataFrame hasil preprocessing
Output: model_knn.joblib dan scaler_knn.joblib (models/),
        confusion matrix (docs/)

Hal penting yang perlu diingat soal KNN:
- Algoritmanya bekerja berdasarkan jarak antar titik data
- Kalau fitur punya skala berbeda (misalnya 'Daily Steps' ribuan
  vs 'Stress Level' cuma 1-10), fitur yang skalanya besar bakal
  mendominasi perhitungan jarak dan hasilnya bisa bias
- Makanya WAJIB pakai StandardScaler sebelum training KNN
- Scaler di-fit HANYA dari data train, bukan dari test
  (kalau fit dari semua data = data leakage)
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
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

sys.path.append(os.path.dirname(__file__))
from preprocessing import load_and_preprocess, pisah_fitur_target

# --- Konfigurasi ---
SEED      = 42
TEST_SIZE = 0.2
K         = 5
DATA_PATH = '../data/Sleep_health_and_lifestyle_dataset.csv'
OUT_DIR   = '../models'
DOCS_DIR  = '../docs'

print("=" * 55)
print("  TRAINING  K-Nearest Neighbors (KNN)")
print("=" * 55)

# Load dan split data
df = load_and_preprocess(DATA_PATH, verbose=False)
X, y = pisah_fitur_target(df)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    random_state=SEED,
    stratify=y          # pastikan proporsi kelas sama di train & test
)

print(f"\nData: {X_train.shape[0]} train / {X_test.shape[0]} test")

# Scaling  fit dari train saja!
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)
print(f"Scaling diterapkan (fit dari train saja, bukan seluruh data -> hindari leakage)")

# Training
print(f"\nMelatih KNN dengan k={K}...")
t0 = time.time()
model = KNeighborsClassifier(
    n_neighbors=K,
    metric='euclidean',
    weights='uniform'
)
model.fit(X_train_sc, y_train)
t_train = time.time() - t0

# Evaluasi
y_pred = model.predict(X_test_sc)
acc    = accuracy_score(y_test, y_pred)

print(f"\nWaktu training : {t_train:.4f} detik")
print(f"Akurasi        : {acc:.4f} ({acc*100:.2f}%)\n")
print("Classification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Confusion matrix
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(DOCS_DIR, exist_ok=True)
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=model.classes_, yticklabels=model.classes_)
plt.title(f'Confusion Matrix: KNN (k={K})', fontsize=13)
plt.xlabel('Prediksi'); plt.ylabel('Aktual')
plt.tight_layout()
plt.savefig(f'{DOCS_DIR}/cm_knn.png', dpi=150)
plt.show()

# Simpan model dan scaler
joblib.dump(model,  f'{OUT_DIR}/model_knn.joblib')
joblib.dump(scaler, f'{OUT_DIR}/scaler_knn.joblib')
print(f"\nModel disimpan  : {OUT_DIR}/model_knn.joblib")
print(f"Scaler disimpan : {OUT_DIR}/scaler_knn.joblib")
