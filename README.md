# MobileNetV3-Small + Adaptive Attention untuk Klasifikasi Lesi Kulit (HAM10000)

*Ablation study* untuk menguji apakah modul **Adaptive Attention** yang ditambahkan ke Lightweight CNN **MobileNetV3-Small** meningkatkan performa klasifikasi 7 kelas lesi kulit pada dataset **HAM10000**.

**Penulis:** [Syarief Choirul Anwar](https://github.com/SYARIEFANWAR) · [Keirio Omar Attallah](https://github.com/OmarAeternal)

---

## Pertanyaan Penelitian

> Apakah penambahan modul Adaptive Attention pada MobileNetV3-Small meningkatkan performa klasifikasi 7 kelas lesi kulit pada HAM10000 secara signifikan?

Dua model dibandingkan secara terkendali (hanya modul attention yang berbeda, split data identik per seed):

| Model | Deskripsi | Parameter |
|---|---|---:|
| **A (Baseline)** | MobileNetV3-Small pretrained ImageNet | 1.525.031 |
| **B (+ Adaptive Attention)** | Baseline + modul `AdaptiveAttention` sebelum Global Average Pooling | 1.587.642 (+4,11%) |

## Modul Adaptive Attention

Dipasang pada feature map `576 × 7 × 7` dan menyesuaikan perhatiannya **untuk setiap citra masukan**, lewat tiga komponen:

1. **Adaptive Channel Attention**: bobot softmax per-citra untuk memadukan fitur `AvgPool` dan `MaxPool`.
2. **Adaptive Multi-Scale Spatial Attention**: dua cabang spasial paralel (konvolusi 3×3 lokal dan 3×3 *dilated* d=3) dengan bobot pemilihan skala per-citra.
3. **Dynamic Gating & Visual Sentinel**: gerbang kontekstual per-citra α(x), β(x), s(x) yang mengatur kekuatan atensi kanal dan spasial.

```
F'  = F  ⊗ ((1 − α) + α · Mc(F))
F'' = F' ⊗ ((1 − β) + β · Ms(F'))
Y   = (1 − s) · F + s · F''
```

## Dataset

[HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000): 10.015 citra dermatoskopi, 7 kelas, 7.470 lesi unik. Kelasnya sangat timpang (rasio sekitar 58:1, kelas `nv` ±67%), jadi metrik utama adalah **macro-F1** dan **balanced accuracy**, bukan akurasi saja.

| Kode | Kelas |
|---|---|
| `akiec` | Actinic keratoses / Bowen |
| `bcc` | Basal cell carcinoma |
| `bkl` | Benign keratosis-like |
| `df` | Dermatofibroma |
| `mel` | Melanoma |
| `nv` | Melanocytic nevi |
| `vasc` | Vascular lesions |

> Dataset **tidak disertakan** di repo ini (±5 GB). Notebook mengunduhnya otomatis dari Kaggle.

## Metodologi

- **Split per `lesion_id`** (70/15/15, stratified) untuk mencegah *data leakage*, karena satu lesi sering difoto lebih dari sekali. Diverifikasi dengan `assert`.
- **Praproses:** center crop 450×450 lalu resize 256×256 (bentuk lesi tidak terdistorsi), input model 224×224.
- **Augmentasi:** standar untuk semua kelas, lebih agresif untuk kelas minoritas (`akiec`, `df`, `vasc`).
- **Imbalance:** Cross-Entropy dengan bobot kelas lunak (pangkat 0,5, rasio `df:nv` turun dari 66:1 ke ±8:1) + label smoothing 0,05. Tersedia juga opsi `focal`, `full_weight`, `sampler`, dan `none`.
- **Training:** AdamW (lr 3e-4), OneCycleLR, mixed precision, early stopping (patience 6, maks 25 epoch), bobot terbaik dipilih dari macro-F1 **validasi**.
- **Evaluasi:** 3 seed (42, 1337, 2024) dengan split berbeda per seed, Model A dan B memakai split yang sama (perbandingan berpasangan), dilengkapi uji **McNemar**.

## Hasil (data uji, rata-rata ± std dari 3 seed)

| Metrik | A: Baseline | B: + Adaptive Attention | Δ (B−A) |
|---|---:|---:|---:|
| Accuracy | 0,7877 ± 0,0140 | 0,7915 ± 0,0123 | +0,0039 |
| Balanced accuracy | 0,5878 ± 0,0065 | 0,6043 ± 0,0251 | +0,0165 |
| **F1 (macro)** | 0,5871 ± 0,0015 | **0,6030 ± 0,0160** | **+0,0159** |
| AUC (OvR macro) | 0,9314 ± 0,0098 | 0,9212 ± 0,0101 | −0,0102 |
| Cohen's Kappa | 0,5910 ± 0,0113 | 0,5899 ± 0,0058 | −0,0011 |
| Recall melanoma | 0,4981 ± 0,0453 | 0,4915 ± 0,0705 | −0,0066 |

**Biaya komputasi:** +62.611 parameter (+4,11%), latensi inferensi 5,72 → 7,03 ms/citra (+1,31 ms) pada GPU Tesla T4.

**F1 per kelas:** kelas minoritas naik pada ketiganya, terutama `df` (+0,102), `akiec` (+0,032), dan `vasc` (+0,002). Kelas `bkl` dan `mel` sedikit turun.

**Uji McNemar (A vs B):** signifikan hanya pada 1 dari 3 seed (seed 42, p = 0,0081). Seed 1337 (p = 0,845) dan 2024 (p = 0,092) tidak signifikan.

### Kesimpulan jujur

Adaptive Attention memberi kenaikan **macro-F1 sekitar +1,6 poin** dan membantu kelas minoritas, dengan tambahan parameter kecil. Namun peningkatannya **belum konsisten secara statistik** (signifikan di 1 dari 3 seed), AUC dan recall melanoma tidak membaik, dan latensi naik. Jadi manfaatnya masih sebatas indikasi, bukan bukti kuat.

### Batasan

- Recall melanoma masih rendah (±0,49), dengan sekitar 42% melanoma yang terlewat diprediksi sebagai `nv`. Model ini **bukan alat diagnosis medis**.
- Hanya 3 seed, sehingga uji signifikansi punya daya terbatas.
- Terdapat celah generalisasi (akurasi latih − validasi) sekitar 14 poin, indikasi overfitting.
- Latensi diukur pada satu GPU (Tesla T4), tidak diuji pada perangkat edge.

## Struktur Repositori

```
.
├── notebook/
│   └── HAM10000_Adaptive_Attention.ipynb   # satu program utuh: data → training → evaluasi → ekspor
├── requirements.txt
└── README.md
```

Notebook mencakup: unduh dataset, EDA, split per lesi, cache praproses, augmentasi, definisi model A/B, training 6 run (2 model × 3 seed), tabel perbandingan, kurva training, confusion matrix, F1 per kelas, recall melanoma, uji McNemar, analisis overfitting, visualisasi Grad-CAM beserta gerbang adaptif, serta penyimpanan model dan verifikasi muat ulang.

## Cara Menjalankan

Notebook dirancang untuk **Google Colab dengan GPU** (diuji pada Tesla T4, ±20 menit per run, total sekitar 2 jam untuk mode penuh).

1. Buka `notebook/HAM10000_Adaptive_Attention.ipynb` di Colab dan pilih runtime GPU.
2. Siapkan API key Kaggle (Kaggle → Settings → API → *Create New Token*). Saat sel pertama dijalankan, notebook meminta username dan key. Kamu juga bisa mengisinya lewat environment variable `KAGGLE_USERNAME` dan `KAGGLE_KEY`.
3. Untuk uji coba cepat, set `QUICK_MODE = True` di sel konfigurasi (1 seed, 10 epoch, sekitar 20 menit). Untuk hasil final biarkan `False`.
4. Jalankan semua sel secara berurutan.

> **Jangan menulis API key Kaggle langsung di kode** atau meng-commit `kaggle.json` ke repositori.

Untuk menjalankan lokal: `pip install -r requirements.txt`, lalu ubah path `/content/...` di `CFG` sesuai folder kamu.

## Teknologi

Python · PyTorch · torchvision · MobileNetV3 · scikit-learn · SciPy · pandas · Matplotlib · Seaborn · Google Colab

## Penulis

- **Syarief Choirul Anwar** — [@SYARIEFANWAR](https://github.com/SYARIEFANWAR)  
  Program Studi Teknik Komputer, Fakultas Ilmu Komputer, Universitas Brawijaya
- **Keirio Omar Attallah** — [@OmarAeternal](https://github.com/OmarAeternal)
