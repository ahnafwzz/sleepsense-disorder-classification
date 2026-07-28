"""
Analisis fitur untuk melihat variabel yang paling berpengaruh
terhadap target Sleep Disorder.

Input : DataFrame hasil preprocessing
Output: grafik korelasi dan feature importance (folder docs/)

Dua pendekatan:
  1. Korelasi Pearson (numerik vs target yang sudah di-encode)
  2. Feature importance dari Decision Tree

Hasilnya dipakai sebagai referensi, bukan filter wajib.
Semua fitur tetap dipertahankan karena jumlahnya masih terkontrol.
"""

import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

sys.path.append(os.path.dirname(__file__))
from preprocessing import load_and_preprocess, pisah_fitur_target


os.makedirs('../docs', exist_ok=True)


def plot_korelasi(X, y, top_n=10):
    """Heatmap korelasi fitur numerik terhadap target."""

    le = LabelEncoder()
    y_enc = pd.Series(le.fit_transform(y), name='Sleep Disorder', index=X.index)
    df_gabung = pd.concat([X, y_enc], axis=1)
    df_num = df_gabung.select_dtypes(include=[np.number])

    corr_target = (
        df_num.corr()['Sleep Disorder']
        .drop('Sleep Disorder')
        .abs()
        .sort_values(ascending=False)
    )

    print("Top fitur paling berkorelasi dengan Sleep Disorder:")
    print(corr_target.head(top_n).round(4).to_string())

    # Heatmap top 10 fitur
    top_cols = corr_target.head(10).index.tolist() + ['Sleep Disorder']
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(
        df_num[top_cols].corr(),
        annot=True, fmt='.2f', cmap='coolwarm',
        linewidths=0.5, vmin=-1, vmax=1, ax=ax
    )
    ax.set_title('Matriks Korelasi Top 10 Fitur vs Sleep Disorder', fontsize=13)
    plt.tight_layout()
    plt.savefig('../docs/correlation_heatmap.png', dpi=150)
    plt.show()

    return corr_target


def plot_feature_importance(X, y, top_n=15):
    """Bar chart feature importance dari Decision Tree."""

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X, y_enc)

    imp_df = pd.DataFrame({
        'Fitur': X.columns,
        'Importance': dt.feature_importances_
    }).sort_values('Importance', ascending=False).head(top_n)

    print("\nFeature Importance (Decision Tree):")
    print(imp_df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#27ae60' if v > 0.05 else '#bdc3c7' for v in imp_df['Importance']]
    ax.barh(imp_df['Fitur'][::-1], imp_df['Importance'][::-1], color=colors[::-1])
    ax.axvline(x=0.05, color='red', linestyle='--', alpha=0.7, label='Threshold 0.05')
    ax.set_xlabel('Importance Score')
    ax.set_title(f'Top {top_n} Feature Importance Decision Tree', fontsize=13)
    ax.legend()
    plt.tight_layout()
    plt.savefig('../docs/feature_importance.png', dpi=150)
    plt.show()

    return imp_df


if __name__ == '__main__':
    df = load_and_preprocess('../data/Sleep_health_and_lifestyle_dataset.csv', verbose=False)
    X, y = pisah_fitur_target(df)

    plot_korelasi(X, y)
    plot_feature_importance(X, y)
