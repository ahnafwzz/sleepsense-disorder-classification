"""
Modul preprocessing dataset Sleep Health & Lifestyle.

Input : path file CSV mentah (data/Sleep_health_and_lifestyle_dataset.csv)
Output: DataFrame bersih dan sudah ter-encode (load_and_preprocess),
        lalu dipisah jadi X dan y lewat pisah_fitur_target

Alur utama:
  1. Load CSV
  2. Tangani NaN pada target (bukan missing value, tapi kelas valid)
  3. Seragamkan label BMI yang tidak konsisten
  4. Feature engineering: pecah Blood Pressure jadi dua kolom
  5. Hapus kolom tidak relevan (Person ID)
  6. Encoding semua fitur kategorikal
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import OrdinalEncoder


def load_and_preprocess(filepath, verbose=True):
    """
    Load dan preprocess dataset Sleep Health & Lifestyle.

    Parameter
    ---------
    filepath : str   - path ke file CSV (pakai path relatif, e.g. '../data/...')
    verbose  : bool  - kalau True, cetak ringkasan tiap langkah

    Return
    ------
    df : pd.DataFrame - dataset bersih siap dipakai modeling
    """

    df = pd.read_csv(filepath)

    if verbose:
        print("=" * 55)
        print("  PREPROCESSING Sleep Health & Lifestyle Dataset")
        print("=" * 55)
        print(f"  Dataset dimuat: {df.shape[0]} baris, {df.shape[1]} kolom\n")

    # --- LANGKAH 1: Tangani NaN pada kolom Sleep Disorder ---
    # Setelah dicek, kolom ini punya 219 nilai NaN. Tapi NaN di sini
    # bukan berarti datanya hilang ini memang orang yang tidak punya
    # gangguan tidur sama sekali. Jadi kita isi dengan string 'None'
    # supaya bisa dijadikan kelas ketiga dalam klasifikasi.
    n_nan = df['Sleep Disorder'].isna().sum()
    df['Sleep Disorder'] = df['Sleep Disorder'].fillna('None')

    if verbose:
        print(f"[1] NaN pada 'Sleep Disorder': {n_nan} baris")
        print(" Diisi 'None' ini kelas valid, bukan data hilang\n")

    # --- LANGKAH 2: Seragamkan label BMI Category ---
    # Ditemukan dua versi: 'Normal' dan 'Normal Weight'.
    # Keduanya identik secara klinis, disatukan jadi 'Normal'.
    df['BMI Category'] = df['BMI Category'].replace('Normal Weight', 'Normal')

    if verbose:
        print(f"[2] BMI diseragamkan: {sorted(df['BMI Category'].unique())}\n")

    # --- LANGKAH 3: Audit duplikat ---
    # Dataset ini sintetik setiap baris punya Person ID unik,
    # sehingga tidak ada duplikat sejati. Baris dengan fitur mirip
    # tapi ID beda = individu berbeda dengan profil serupa.
    # Tidak dilakukan penghapusan agar data tetap 374 baris.
    n_dup = df.duplicated().sum()
    if verbose:
        print(f"[3] Duplikat sejati: {n_dup} -> tidak perlu dihapus\n")

    # --- LANGKAH 4 & 5: Hapus ID, pecah Blood Pressure ---
    df = df.drop(columns=['Person ID'])
    df[['Systolic', 'Diastolic']] = (
        df['Blood Pressure'].str.split('/', expand=True).astype(int)
    )
    df = df.drop(columns=['Blood Pressure'])

    if verbose:
        print("[4] 'Person ID' dihapus")
        print("[5] 'Blood Pressure' -> 'Systolic' & 'Diastolic'\n")

    # --- LANGKAH 6: Encoding ---
    # Gender -> binary (Male=0, Female=1)
    df['Gender'] = df['Gender'].map({'Male': 0, 'Female': 1})

    # BMI Category -> ordinal dengan urutan eksplisit
    # PENTING: pakai OrdinalEncoder bukan LabelEncoder supaya urutannya
    # Normal(0) < Overweight(1) < Obese(2), tidak acak seperti alfabetis
    oe = OrdinalEncoder(categories=[['Normal', 'Overweight', 'Obese']])
    df['BMI Category'] = oe.fit_transform(df[['BMI Category']]).astype(int)

    # Occupation -> One-Hot (tidak ada urutan antar profesi)
    df = pd.get_dummies(df, columns=['Occupation'], prefix='Occ')

    if verbose:
        print("[6] Encoding:")
        print("    Gender       -> binary map")
        print("    BMI Category -> OrdinalEncoder (Normal=0, Overweight=1, Obese=2)")
        print("    Occupation   -> One-Hot Encoding")
        print(f"\n    Kolom akhir  : {df.shape[1]}")
        print(f"    Missing value: {df.isnull().sum().sum()}")
        print(f"    Dataset siap : {df.shape[0]} baris x {df.shape[1]} kolom\n")

    return df


def pisah_fitur_target(df):
    """Pisah dataframe jadi X (fitur) dan y (target)."""
    X = df.drop(columns=['Sleep Disorder'])
    y = df['Sleep Disorder']
    return X, y


if __name__ == '__main__':
    # Jalankan dari dalam folder src/ -> path relatif ke data/
    df = load_and_preprocess('../data/Sleep_health_and_lifestyle_dataset.csv')
    X, y = pisah_fitur_target(df)
    print("Distribusi kelas:")
    print(y.value_counts())
