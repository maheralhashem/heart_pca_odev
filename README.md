# Temel Bileşen Analizi (PCA) ile Özellik İndirgeme: Heart Disease (UCI Cleveland)

Bu depo, **Heart Disease (UCI Cleveland)** veri seti üzerinde yürütülen Keşifsel Veri Analizi (EDA), Temel Bileşen Analizi (PCA) ve Lojistik Regresyon sınıflandırma çalışmasının Python/MATLAB kodlarını, oluşturulan grafikleri ve IMRAD formatındaki makalesini içermektedir.

**Yazar:** Maher Alhashem  
**Tarih:** 2 Aralık 2026

---

## Veri Seti Özeti

* **Kaynak:** UCI Machine Learning Repository — Heart Disease (Cleveland)
* **Gözlem Sayısı:** 303 hasta (164 Sağlıklı / 139 Kalp Hastası)
* **Özellik Sayısı:** 13 klinik değişken (`age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal`)
* **Ön İşleme:** Z-skoru standartlaştırma, $\vert{}z\vert{} > 3$ aykırı değer analizi, Pearson ve Spearman korelasyon matrisleri

---

## Depo Yapısı

```text
.
├── README.md
├── heart.csv                                   # Veri seti
├── heart_pca_analysis.py                       # Python analiz betiği
├── heart_pca_analysis.m                        # MATLAB analiz betiği
├── Maher_Alhashem_HeartDisease_PCA_IMRAD.docx  # IMRAD formatında akademik makale
└── outputs/                                    # Üretilen tüm grafikler ve tablolar
    ├── tablo1_eda_istatistikler.csv
    ├── tablo2_bilesen_yukleri.csv
    ├── sekil1_sinif_dagilimi.png
    ├── sekil2_korelasyon_matrisi.png
    ├── sekil3_scree_plot.png
    ├── sekil4_pc1_pc2_izdusum.png
    ├── sekil5_bilesen_basarimi.png
    ├── sekil6_karisiklik_matrisi_pca.png
    ├── sekil7_karisiklik_matrisi_tum.png
    ├── sekil8_spearman_korelasyon.png
    ├── sekil9_kutu_grafikleri.png
    ├── sekil10_histogram_kde.png
    └── sekil11_paralel_koordinatlar.png
