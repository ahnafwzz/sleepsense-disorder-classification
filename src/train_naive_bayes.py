"""
Training dan evaluasi model Gaussian Naive Bayes.

Input : DataFrame hasil preprocessing
Output: model_naive_bayes.joblib (models/),
        confusion matrix (docs/)

Naive Bayes bekerja dengan menghitung probabilitas:
P(kelas | fitur) ∝ P(fitur | kelas) x P(kelas)

Asumsi 'naive'-nya: semua fitur dianggap independen satu sama lain.
Tentu di data nyata ini tidak selalu benar (misalnya BMI dan
Systolic kemungkinan berkorelasi), tapi dalam praktiknya NB
tetap sering memberikan hasil yang cukup baik.

GaussianNB dipilih karena fitur-fiturnya numerik (kontinu),
sehingga diasumsikan berdistribusi Gaussian per kelas.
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
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

sys.path.append(os.path.dirname(__file__))
from preprocessing import load_and_preprocess, pisah_fitur_target

# --- Konfigurasi ---
SEED      = 42
TEST_SIZE = 0.2
DATA_PATH = '../data/Sleep_health_and_lifestyle_dataset.csv'
OUT_DIR   = '../models'
DOCS_DIR  = '../docs'

print("=" * 55)
print("  TRAINING  Gaussian Naive Bayes")
print("=" * 55)

# Load dan split
df = load_and_preprocess(DATA_PATH, verbose=False)
X, y = pisah_fitur_target(df)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
)
print(f"\nData: {X_train.shape[0]} train / {X_test.shape[0]} test")

# Training
print("\nMelatih Naive Bayes...")
t0 = time.time()
model = GaussianNB(var_smoothing=1e-9)
model.fit(X_train, y_train)
t_train = time.time() - t0

# Evaluasi
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)
acc    = accuracy_score(y_test, y_pred)

print(f"\nWaktu training : {t_train:.6f} detik (sangat cepat!)")
print(f"Akurasi        : {acc:.4f} ({acc*100:.2f}%)\n")
print("Classification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Confidence distribution
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(DOCS_DIR, exist_ok=True)
max_prob = y_prob.max(axis=1)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges',
            xticklabels=model.classes_, yticklabels=model.classes_, ax=axes[0])
axes[0].set_title('Confusion Matrix: Naive Bayes', fontsize=12)
axes[0].set_xlabel('Prediksi'); axes[0].set_ylabel('Aktual')

# Distribusi confidence  berguna buat lihat seberapa yakin model tiap prediksi
axes[1].hist(max_prob, bins=20, color='#e67e22', edgecolor='white', alpha=0.85)
axes[1].axvline(x=0.8, color='red', linestyle='--', alpha=0.7, label='Conf. 0.8')
axes[1].set_xlabel('Max Probabilitas (Confidence)')
axes[1].set_ylabel('Jumlah Sampel')
axes[1].set_title('Distribusi Confidence Prediksi', fontsize=12)
axes[1].legend()

plt.suptitle('Evaluasi Gaussian Naive Bayes', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{DOCS_DIR}/cm_naive_bayes.png', dpi=150)
plt.show()

# Simpan model
joblib.dump(model, f'{OUT_DIR}/model_naive_bayes.joblib')
print(f"\nModel disimpan: {OUT_DIR}/model_naive_bayes.joblib")
