import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from pandas.plotting import parallel_coordinates

warnings.filterwarnings("ignore")

# 1. Ayarlar ve klasör oluşturma
DATA_PATH = "heart.csv"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)
RANDOM_STATE = 42

print(f"Python Kütüphane Sürümleri -> scikit-learn: {sklearn.__version__}, "
      f"numpy: {np.__version__}, pandas: {pd.__version__}\n")

# 2. Veri yükleme ve temizleme
column_names = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
]

df = pd.read_csv(DATA_PATH, na_values=["?", "NA", " "])

# Sütun isimleri yoksa ekle
if "age" not in df.columns and df.shape[1] == 14:
    df = pd.read_csv(DATA_PATH, names=column_names, na_values=["?", "NA", " "])

# Hedef değişkeni ikili hale getir (0: Sağlıklı, 1: Hasta)
if "num" in df.columns:
    df.rename(columns={"num": "target"}, inplace=True)
df["target"] = (df["target"] > 0).astype(int)

print("=== 1. VERİ SETİ ÖZETİ (TEMİZLEME ÖNCESİ) ===")
print(f"Toplam Gözlem: {df.shape[0]}, Özellik Sayısı: {df.shape[1] - 1}")
print("Eksik Değerler:\n", df.isnull().sum()[df.isnull().sum() > 0])

# Eksik değerleri temizle
df_clean = df.dropna().reset_index(drop=True)
print(f"\nTemizleme Sonrası Gözlem Sayısı: {df_clean.shape[0]}")
print("Sınıf Dağılımı (0: Sağlıklı, 1: Kalp Hastası):\n", df_clean["target"].value_counts())

X = df_clean.drop(columns=["target"])
y = df_clean["target"]
feature_names = X.columns.tolist()

# 3. Keşifsel veri analizi (EDA)
# Tanımlayıcı istatistikler
eda_stats = X.describe().T[["mean", "std", "min", "50%", "max"]]
eda_stats.columns = ["Ortalama", "Std. Sapma", "Min", "Medyan", "Maks"]
eda_stats.to_csv(os.path.join(OUTPUT_DIR, "tablo1_eda_istatistikler.csv"))
print("\n=== 2. EDA İSTATİSTİKLERİ (Tablo 1 kaydedildi) ===")
print(eda_stats.round(2))

# Sınıf dağılımı grafiği
plt.figure(figsize=(6, 4))
ax = sns.countplot(x=y, palette=["#3b82f6", "#ef4444"])
ax.set_xticklabels(["Sağlıklı (0)", "Kalp Hastası (1)"])
plt.title("Sınıf Dağılımı (Heart Disease Veri Seti)", fontsize=12, fontweight="bold")
plt.xlabel("Sınıf")
plt.ylabel("Gözlem Sayısı")
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2., p.get_height()),
                ha="center", va="bottom", fontsize=11, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "sekil1_sinif_dagilimi.png"), dpi=300)
plt.close()

# Pearson korelasyon matrisi
plt.figure(figsize=(11, 9))
corr_matrix = df_clean.corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(
    corr_matrix, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
    center=0, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}
)
plt.title("Özellikler Arası Pearson Korelasyon Matrisi", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "sekil2_korelasyon_matrisi.png"), dpi=300)
plt.close()

# 4. Standartlaştırma etkisi (Ham vs Standartlaştırılmış PCA)
pca_raw = PCA().fit(X)
X_std = StandardScaler().fit_transform(X)
pca_std = PCA().fit(X_std)

print("\n=== 3. STANDARTLAŞTIRMA ETKİSİ ===")
print(f"Ham Veri (Standartlaştırmasız) PC1 Açıklanan Varyans: %{pca_raw.explained_variance_ratio_[0]*100:.2f}")
print(f"Standartlaştırılmış Veri PC1 Açıklanan Varyans:       %{pca_std.explained_variance_ratio_[0]*100:.2f}")
print("Standartlaştırılmış Özdeğerler (Eigenvalues):", np.round(pca_std.explained_variance_, 3))
print("Kümülatif Açıklanan Varyans (%):", np.round(pca_std.explained_variance_ratio_.cumsum() * 100, 2))

# 5. Yamaç grafiği (Scree Plot) ve kümülatif varyans
eigenvalues = pca_std.explained_variance_
evr = pca_std.explained_variance_ratio_ * 100
cum_evr = np.cumsum(evr)
pcs = [f"PC{i+1}" for i in range(len(feature_names))]

fig, ax1 = plt.subplots(figsize=(10, 5.5))
colors = ["#2563eb" if ev > 1.0 else "#cbd5e1" for ev in eigenvalues]
bars = ax1.bar(pcs, evr, color=colors, alpha=0.9, label="Açıklanan Varyans (%)")
ax1.plot(pcs, cum_evr, color="#1e293b", marker="o", linewidth=2, label="Kümülatif Varyans (%)")
ax1.axhline(80, color="gray", linestyle="--", linewidth=1, label="%80 Eşiği")
ax1.axhline(95, color="darkgray", linestyle=":", linewidth=1, label="%95 Eşiği")

ax1.set_ylim(0, 108)
ax1.set_xlabel("Temel Bileşenler", fontsize=11)
ax1.set_ylabel("Açıklanan Varyans Oranı (%)", fontsize=11)
ax1.set_title("Yamaç Grafiği (Scree Plot) ve Kümülatif Açıklanan Varyans\n"
              "(Mavi çubuklar: Kaiser Ölçütü λ > 1)", fontsize=12, fontweight="bold")
ax1.legend(loc="center right")
ax1.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "sekil3_scree_plot.png"), dpi=300)
plt.close()

# 6. Bileşen yükleri ve 2B izdüşüm
loadings = pd.DataFrame(
    pca_std.components_[:2].T,
    columns=["PC1", "PC2"],
    index=feature_names
)
loadings.to_csv(os.path.join(OUTPUT_DIR, "tablo2_bilesen_yukleri.csv"))
print("\n=== 4. İLK İKİ BİLEŞEN YÜKLERİ (Tablo 2 kaydedildi) ===")
print(loadings.round(3))

# PC1 ve PC2 izdüşüm grafiği
X_pca_2d = pca_std.transform(X_std)[:, :2]
plt.figure(figsize=(8, 6))
for cls, color, label in [(0, "#3b82f6", "Sağlıklı (0)"), (1, "#ef4444", "Kalp Hastası (1)")]:
    idx = (y == cls)
    plt.scatter(X_pca_2d[idx, 0], X_pca_2d[idx, 1], c=color, label=label, alpha=0.7, edgecolors="w", s=60)
    center = X_pca_2d[idx].mean(axis=0)
    plt.scatter(center[0], center[1], c=color, marker="o", s=220, edgecolors="black", linewidths=2)

plt.axhline(0, color="gray", linewidth=0.8, alpha=0.5)
plt.axvline(0, color="gray", linewidth=0.8, alpha=0.5)
plt.xlabel(f"PC1 (Varyansın %{evr[0]:.1f}'i)", fontsize=11)
plt.ylabel(f"PC2 (Varyansın %{evr[1]:.1f}'i)", fontsize=11)
plt.title("Standartlaştırılmış Verinin PC1–PC2 Düzlemine İzdüşümü", fontsize=12, fontweight="bold")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "sekil4_pc1_pc2_izdusum.png"), dpi=300)
plt.close()

# 7. Veri bölme: %70 Eğitim | %15 Doğrulama | %15 Test
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.15, stratify=y, random_state=RANDOM_STATE
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.1765, stratify=y_train_val, random_state=RANDOM_STATE
)

print("\n=== 5. VERİ BÖLÜNME ORANLARI ===")
print(f"Eğitim (Train):     {len(X_train)} örnek (%{len(X_train)/len(X)*100:.1f})")
print(f"Doğrulama (Val):    {len(X_val)} örnek (%{len(X_val)/len(X)*100:.1f})")
print(f"Test:               {len(X_test)} örnek (%{len(X_test)/len(X)*100:.1f})")

# 8. Pipeline ile bileşen sayısına göre çapraz doğrulama
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
k_values = range(1, len(feature_names) + 1)
cv_means, cv_stds, val_accs = [], [], []

for k in k_values:
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=k)),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
    ])
    scores = cross_val_score(pipe, X_train_val, y_train_val, cv=cv, scoring="accuracy")
    cv_means.append(scores.mean() * 100)
    cv_stds.append(scores.std() * 100)

    pipe.fit(X_train, y_train)
    val_accs.append(accuracy_score(y_val, pipe.predict(X_val)) * 100)

best_k = k_values[int(np.argmax(cv_means))]
print(f"\nEn İyi Bileşen Sayısı (10-Katlı ÇD): k = {best_k} (Doğruluk: %{max(cv_means):.2f})")

# Bileşen sayısına göre başarım grafiği
plt.figure(figsize=(9, 5))
plt.errorbar(k_values, cv_means, yerr=cv_stds, fmt="-o", color="#1e293b", ecolor="#94a3b8",
             capsize=4, linewidth=2, label="10-Katlı ÇD Ortalaması (±1 Std)")
plt.axhline(cv_means[-1], color="#ef4444", linestyle="--", label=f"Tüm Özellikler (k=13): %{cv_means[-1]:.1f}")
plt.scatter([best_k], [max(cv_means)], color="#2563eb", s=120, zorder=5, label=f"En İyi k={best_k} (%{max(cv_means):.1f})")
plt.xticks(k_values)
plt.xlabel("Bileşen Sayısı (k)", fontsize=11)
plt.ylabel("Sınıflandırma Doğruluğu (%)", fontsize=11)
plt.title("Bileşen Sayısına Göre Lojistik Regresyon Başarımı", fontsize=12, fontweight="bold")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "sekil5_bilesen_basarimi.png"), dpi=300)
plt.close()

# 9. Test kümesi değerlendirmesi ve karışıklık matrisi
def evaluate_on_test(k_comp, title_suffix, filename):
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=k_comp)),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
    ])
    pipe.fit(X_train_val, y_train_val)
    y_pred = pipe.predict(X_test)

    acc = accuracy_score(y_test, y_pred) * 100
    prec = precision_score(y_test, y_pred) * 100
    rec = recall_score(y_test, y_pred) * 100
    f1 = f1_score(y_test, y_pred) * 100
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n--- TEST SONUÇLARI ({title_suffix}) ---")
    print(f"Accuracy: %{acc:.2f} | Precision: %{prec:.2f} | Recall: %{rec:.2f} | F1-Score: %{f1:.2f}")
    print(classification_report(y_test, y_pred, target_names=["Sağlıklı (0)", "Kalp Hastası (1)"]))

    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Sağlıklı (0)", "Kalp Hastası (1)"],
                yticklabels=["Sağlıklı (0)", "Kalp Hastası (1)"])
    plt.title(f"Karışıklık Matrisi — {title_suffix}\n(Test Doğruluğu: %{acc:.1f}, Recall: %{rec:.1f})",
              fontsize=11, fontweight="bold")
    plt.xlabel("Tahmin Edilen Sınıf")
    plt.ylabel("Gerçek Sınıf")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300)
    plt.close()

evaluate_on_test(best_k, f"PCA (k={best_k})", "sekil6_karisiklik_matrisi_pca.png")
evaluate_on_test(len(feature_names), "Tüm Özellikler (k=13)", "sekil7_karisiklik_matrisi_tum.png")

# 10. Ek analizler (Aykırı değerler, Spearman, EDA grafikleri, Whitening)
# Z-skoru ile aykırı değer analizi
z_scores = np.abs((X - X.mean()) / X.std())
outlier_counts = (z_scores > 3).sum()
print("\n=== 6. Z-SKORU İLE AYKIRI DEĞER ANALİZİ (|z| > 3) ===")
print(outlier_counts[outlier_counts > 0])

# Spearman korelasyon matrisi
plt.figure(figsize=(11, 9))
spearman_corr = df_clean.corr(method="spearman")
mask = np.triu(np.ones_like(spearman_corr, dtype=bool))
sns.heatmap(
    spearman_corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
    center=0, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}
)
plt.title("Özellikler Arası Spearman Korelasyon Matrisi", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "sekil8_spearman_korelasyon.png"), dpi=300)
plt.close()

# Kutu grafikleri (Box Plot) ve Histogram + KDE
cont_features = ["age", "trestbps", "chol", "thalach"]

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for ax, col in zip(axes.flatten(), cont_features):
    sns.boxplot(x=y, y=df_clean[col], palette=["#3b82f6", "#ef4444"], ax=ax)
    ax.set_xticklabels(["Sağlıklı (0)", "Kalp Hastası (1)"])
    ax.set_title(f"{col} — Sınıfa Göre Kutu Grafiği", fontweight="bold")
    ax.set_xlabel("")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "sekil9_kutu_grafikleri.png"), dpi=300)
plt.close()

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for ax, col in zip(axes.flatten(), cont_features):
    sns.histplot(data=df_clean, x=col, hue="target", kde=True, palette=["#3b82f6", "#ef4444"], ax=ax)
    ax.set_title(f"{col} — Histogram ve KDE Eğrisi", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "sekil10_histogram_kde.png"), dpi=300)
plt.close()

# Paralel koordinatlar grafiği
df_std_plot = pd.DataFrame(X_std, columns=feature_names)
df_std_plot["Sınıf"] = y.map({0: "Sağlıklı", 1: "Kalp Hastası"}).values

plt.figure(figsize=(12, 5.5))
parallel_coordinates(df_std_plot, "Sınıf", color=["#3b82f6", "#ef4444"], alpha=0.35)
plt.title("Standartlaştırılmış Özellikler için Paralel Koordinatlar Grafiği", fontsize=12, fontweight="bold")
plt.xticks(rotation=30)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "sekil11_paralel_koordinatlar.png"), dpi=300)
plt.close()

# PCA Whitening (Sphering) karşılaştırması
pipe_whiten = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=best_k, whiten=True)),
    ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
])
whiten_cv = cross_val_score(pipe_whiten, X_train_val, y_train_val, cv=cv, scoring="accuracy").mean() * 100
pipe_whiten.fit(X_train_val, y_train_val)
y_pred_w = pipe_whiten.predict(X_test)

print("\n=== 7. PCA WHITENING (SPHERING) KARŞILAŞTIRMASI ===")
print(f"PCA (k={best_k}, whiten=False) 10-Katlı ÇD: %{max(cv_means):.2f}")
print(f"PCA (k={best_k}, whiten=True)  10-Katlı ÇD: %{whiten_cv:.2f}")
print(f"PCA Whitening Test Doğruluğu: %{accuracy_score(y_test, y_pred_w)*100:.2f} | "
      f"Recall: %{recall_score(y_test, y_pred_w)*100:.2f}")

print(f"\nTüm grafikler ve tablolar '{OUTPUT_DIR}/' klasörüne başarıyla kaydedildi!")