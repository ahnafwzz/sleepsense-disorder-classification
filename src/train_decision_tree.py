"""
Training dan evaluasi model Decision Tree.

Input : DataFrame hasil preprocessing
Output: model_decision_tree.joblib dan best_model.joblib (models/),
        confusion matrix, feature importance, dan visualisasi pohon (docs/)

Kenapa Decision Tree tidak perlu scaling:
- DT bekerja berdasarkan threshold nilai fitur di tiap split node
- Tidak ada perhitungan jarak seperti KNN
- Skala fitur tidak mempengaruhi hasil split
- Jadi X_train langsung dipakai tanpa StandardScaler

Catatan hasil eksperimen:
- Decision Tree punya akurasi lebih rendah (90.67%) dibanding
  KNN dan Naive Bayes (~93.33%), tapi ini dipilih sebagai best_model
  karena interpretabilitas paling tinggi pohon keputusannya bisa
  divisualisasi dan dijelaskan secara logis ke non-teknis.
  Untuk keperluan screening kesehatan, kemampuan menjelaskan
  "kenapa didiagnosis ini" lebih penting daripada akurasi tipis di atas kertas.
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
from sklearn.tree import DecisionTreeClassifier, plot_tree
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
print("  TRAINING  Decision Tree Classifier")
print("=" * 55)

# Load dan split
df = load_and_preprocess(DATA_PATH, verbose=False)
X, y = pisah_fitur_target(df)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
)
print(f"\nData: {X_train.shape[0]} train / {X_test.shape[0]} test")

# --- Eksperimen max_depth untuk justifikasi pruning ---
print("\nEksperimen max_depth (untuk justifikasi konfigurasi final):")
for md in [3, 5, 10, None]:
    m_exp = DecisionTreeClassifier(criterion='gini', max_depth=md, random_state=SEED)
    m_exp.fit(X_train, y_train)
    tr_acc = accuracy_score(y_train, m_exp.predict(X_train))
    te_acc = accuracy_score(y_test,  m_exp.predict(X_test))
    gap    = tr_acc - te_acc
    label  = '(overfit)' if gap > 0.05 else '(OK)'
    print(f"  max_depth={str(md):4s} | train={tr_acc:.4f} | test={te_acc:.4f} "
          f"| gap={gap:.4f} {label} | depth={m_exp.get_depth()} | leaves={m_exp.get_n_leaves()}")
    
# Training  tidak perlu scaling untuk Decision Tree
print("\nMelatih Decision Tree...")
t0 = time.time()
model = DecisionTreeClassifier(
    criterion='gini',       # pakai Gini impurity (standar dan lebih cepat dari entropy)
    max_depth=None,         # biarkan pohon tumbuh penuh dulu, lihat hasilnya
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=SEED
)
model.fit(X_train, y_train)
t_train = time.time() - t0

# Evaluasi
y_pred = model.predict(X_test)
acc    = accuracy_score(y_test, y_pred)

print(f"\nWaktu training  : {t_train:.4f} detik")
print(f"Akurasi         : {acc:.4f} ({acc*100:.2f}%)")
print(f"Kedalaman pohon : {model.get_depth()}")
print(f"Jumlah leaf     : {model.get_n_leaves()}\n")
print("Classification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Feature importance
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(DOCS_DIR, exist_ok=True)
imp_df = pd.DataFrame({
    'Fitur': X.columns,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)
print("Top 8 fitur paling penting:")
print(imp_df.head(8).to_string(index=False))

# Grafik feature importance dari model final
top = imp_df.head(10).iloc[::-1]
warna = ['#27ae60' if v >= 0.1 else '#bdc3c7' for v in top['Importance']]
plt.figure(figsize=(9, 5))
plt.barh(top['Fitur'], top['Importance'], color=warna)
plt.title('Top 10 Feature Importance: Decision Tree', fontsize=13)
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig(f'{DOCS_DIR}/feature_importance_dt.png', dpi=150)
plt.show()

# Confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
            xticklabels=model.classes_, yticklabels=model.classes_)
plt.title('Confusion Matrix: Decision Tree', fontsize=13)
plt.xlabel('Prediksi'); plt.ylabel('Aktual')
plt.tight_layout()
plt.savefig(f'{DOCS_DIR}/cm_decision_tree.png', dpi=150)
plt.show()

# Visualisasi pohon (3 level agar terbaca)
plt.figure(figsize=(22, 8))
plot_tree(model, feature_names=X.columns, class_names=model.classes_,
          filled=True, max_depth=3, fontsize=8, rounded=True)
plt.title('Visualisasi Decision Tree: 3 Level Pertama', fontsize=13)
plt.tight_layout()
plt.savefig(f'{DOCS_DIR}/decision_tree_viz.png', dpi=150)
plt.show()

# Simpan  juga sebagai best_model
joblib.dump(model, f'{OUT_DIR}/model_decision_tree.joblib')
joblib.dump(model, f'{OUT_DIR}/best_model.joblib')
print(f"\nModel disimpan       : {OUT_DIR}/model_decision_tree.joblib")
print(f"Best model disimpan  : {OUT_DIR}/best_model.joblib")
