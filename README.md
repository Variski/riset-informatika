# Deteksi Audio Deepfake Menggunakan EfficientNet-B0 dan CBAM Berbasis Log-Mel Spectrogram

Repo tugas UTS dan UAS mata kuliah riset informatika.

**Deva Helal Eka Variski** · NPM 23081010313 · Informatika, UPN "Veteran" Jawa Timur

> Riset kecil ini memakai topik skripsi penulis dengan judul yang sama. Dokumen UTS berisi rencana. Dokumen UAS berisi hasil dari 12 kali pelatihan.

## Ringkasan

Model mengklasifikasikan audio menjadi *Real* (suara manusia) atau *AI Generated* (suara buatan AI). Alurnya:

1. Audio diubah menjadi Log-Mel *Spectrogram* 128 × 501.
2. Gambar tersebut dibaca oleh EfficientNet-B0 pralatih ImageNet, lalu oleh CBAM (*attention*).
3. Model mengeluarkan probabilitas AI.

Eksperimen membandingkan:

- **Model**: EfficientNet-B0 tanpa CBAM (*baseline*) vs dengan CBAM.
- **Data latih**: S1 (Kaggle saja) vs S2 (Kaggle + Common Voice English).
- **Seed**: 42, 123, 2026, sehingga ada 12 kali pelatihan.

Temuan utama (rata-rata 3 *seed*):

| Temuan | Angka |
|---|---|
| Suara asli Common Voice yang dikenali *Real* | S1: 5,9% (*baseline*), 2,7% (CBAM) → S2: 88,0%, 89,2% (*p* = 0,0024 dan 0,0004) |
| EER uji Kaggle (*trade-off*) | S1: 0,105, 0,073 → S2: 0,189, 0,205 (*p* = 0,025 dan 0,018) |
| CBAM vs *baseline* | Tidak signifikan (*p* = 0,09–0,80) |
| Model untuk prototipe | S2 + CBAM *seed* 123, EER validasi 0,0807 |

## Isi Repo

### Tugas UTS

| No | Tugas | Berkas |
|---|---|---|
| 1 | Proposal Penelitian | [UTS/01-proposal-penelitian.md](UTS/01-proposal-penelitian.md) |
| 2 | Dataset Rencana Riset Kecil | [UTS/02-dataset-rencana-riset-kecil.md](UTS/02-dataset-rencana-riset-kecil.md) |
| 3 | Research Gap | [UTS/03-research-gap.md](UTS/03-research-gap.md) |
| 4 | Research Mind Map | [UTS/04-research-mind-map.md](UTS/04-research-mind-map.md) ([PNG](gambar/mind_map.png)) |
| 5 | Rencana Evaluation Metric | [UTS/05-rencana-evaluation-metric.md](UTS/05-rencana-evaluation-metric.md) |

### Tugas UAS

| No | Tugas | Berkas |
|---|---|---|
| 1 | Draft Paper Publikasi | [UAS/01-draft-paper.md](UAS/01-draft-paper.md) |
| 2 | Dataset yang telah digunakan | [UAS/02-dataset-riset-kecil.md](UAS/02-dataset-riset-kecil.md) + [data/](data/) |
| 3 | Slide Presentasi | [UAS/slide-presentasi.pdf](UAS/slide-presentasi.pdf) (sumber: [03-slide-presentasi.md](UAS/03-slide-presentasi.md), format [Marp](https://marp.app)) |

### Folder Pendukung

```
├── data/
│   ├── split.csv              # 7.447 audio awal + pembagian train/val/test
│   ├── trim_index.csv         # posisi bicara setelah pemangkasan hening
│   └── dataset_final.csv      # 7.357 audio yang dipakai (kolom `dipakai`)
├── hasil/
│   ├── results.csv            # metrik 12 run
│   ├── summary_scenarios.csv  # rata-rata ± std per skenario & model
│   ├── uji_cbam_vs_baseline.csv
│   ├── uji_pengaruh_english.csv
│   ├── per_generator_cbam_seed42.csv
│   └── history/               # riwayat loss & EER per epoch (12 run)
├── kode/
│   ├── eksperimen_v5.ipynb    # notebook pelatihan & evaluasi (Kaggle, GPU)
│   ├── demo_gradio_v5.ipynb   # uji rekaman sendiri & prototipe Gradio
│   └── buat_dataset_final.py
├── gambar/                    # grafik untuk paper & slide
└── REFERENSI.md               # daftar pustaka bersama (41 rujukan)
```

## Reproduksi Singkat

1. Unduh [Audio Deepfake Detection Dataset](https://www.kaggle.com/datasets/adarshsingh0903/audio-deepfake-detection-dataset) dan Common Voice English *Scripted Speech* 26.0.
2. Jalankan `kode/eksperimen_v5.ipynb` di Kaggle Notebook dengan GPU. Pembagian data mengikuti `data/split.csv`.
3. Jalankan `python kode/buat_dataset_final.py` dari folder utama repo untuk membuat ulang daftar data final.
4. Untuk demo, buka `kode/demo_gradio_v5.ipynb` dengan *checkpoint* `kaggle_en_cbam_d5_s123.pt`.

Berkas audio dan *checkpoint* model tidak disertakan karena ukurannya besar dan mengikuti lisensi masing-masing sumber.
