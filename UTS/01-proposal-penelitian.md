# Proposal Penelitian

**Judul:** Deteksi Audio *Deepfake* Menggunakan EfficientNet-B0 dan CBAM Berbasis Log-Mel *Spectrogram*

**Peneliti:** Deva Helal Eka Variski (23081010313), Informatika, Fakultas Ilmu Komputer, UPN "Veteran" Jawa Timur

> Catatan: riset kecil ini memakai topik skripsi penulis. Proposal ini berisi **rencana**, bukan hasil. Hasil eksperimen ada di folder [`UAS/`](../UAS/).

---

## 1. Latar Belakang

Teknologi *text-to-speech* (TTS) dan *voice cloning* sekarang bisa menghasilkan ucapan yang sangat mirip suara manusia. Sebagian sistem bahkan bisa meniru suara seseorang hanya dari sampel rekaman yang singkat [1][2]. Audio yang dibuat atau diubah dengan kecerdasan buatan seperti ini disebut audio *deepfake* [3], dan penyalahgunaannya sudah nyata:

- Pindrop melaporkan upaya penipuan berbasis *deepfake* naik lebih dari 1.300% sepanjang 2024 [4].
- Survei McAfee terhadap 7.054 responden di tujuh negara menemukan seperempat responden pernah mengalami atau mengenal korban penipuan suara AI [5].

Perbedaan suara asli dan suara sintetis sering berupa pola akustik halus yang sulit dikenali telinga. Karena itu dibutuhkan detektor otomatis. Salah satu pendekatan yang umum adalah mengubah audio menjadi *spectrogram*, lalu mengklasifikasikannya dengan *Convolutional Neural Network* (CNN) seperti mengklasifikasikan citra [8][9]. *Log-Mel Spectrogram* banyak dipakai karena skalanya menyerupai pendengaran manusia dan rentang dinamikanya dimampatkan secara logaritmik [10][11].

EfficientNet-B0 adalah CNN pralatih yang ringan, sekitar 5,3 juta parameter [12]. Namun Pham dkk. melaporkan EfficientNet-B0 hanya mencapai EER 48% pada ASVspoof 2019 LA, dengan masukan *spectrogram* 64×64 dan tanpa modul *attention* [13]. Di sisi lain, *Convolutional Block Attention Module* (CBAM) [14] terbukti efektif pada *backbone* lain untuk deteksi suara palsu, yaitu ResNet 1D [15] dan VGGish [16].

Selain arsitektur, data juga berpengaruh. Pada dataset audio *deepfake* Kaggle [18], semua suara asli berasal dari LibriTTS, yaitu rekaman buku audio yang bersih dari 37 pembicara [19]. Akibatnya, model berisiko belajar "rekaman bersih = asli" alih-alih belajar jejak sintesis. Wang dkk. juga menunjukkan bahwa detektor mutakhir sering salah menuduh suara manusia baru sebagai suara palsu [24].

## 2. Rumusan Masalah

1. Bagaimana merancang model deteksi audio *deepfake* yang mengintegrasikan EfficientNet-B0 dan CBAM dalam satu *pipeline* klasifikasi biner berbasis Log-Mel *Spectrogram*?
2. Bagaimana kinerja model tersebut berdasarkan EER, *accuracy*, *precision*, *recall*, *F1-score*, dan ROC-AUC, dan bagaimana pengaruh CBAM dibanding EfficientNet-B0 tanpa CBAM?
3. Bagaimana pengaruh penambahan suara asli yang beragam (Common Voice) terhadap kemampuan model mengenali suara manusia dari kondisi rekaman yang berbeda?
4. Bagaimana mengimplementasikan model terbaik ke prototipe aplikasi web berbasis Gradio?

## 3. Tujuan

1. Merancang model EfficientNet-B0 + CBAM berbasis Log-Mel *Spectrogram* untuk klasifikasi *Real* vs *AI Generated*.
2. Mengukur kontribusi CBAM melalui studi ablasi pada tiga *random seed*.
3. Mengukur pengaruh data suara asli yang beragam melalui dua skenario data latih.
4. Membangun prototipe web Gradio dari model terbaik.

## 4. Batasan

- Hanya ucapan berbahasa Inggris.
- Klasifikasi biner: *Real* dan *AI Generated*. Jenis generator tidak diidentifikasi.
- *Voice conversion* dan serangan *replay* tidak dikaji khusus.
- Fitur: Log-Mel *Spectrogram* dari audio 16 kHz mono, potongan 5 detik.
- Satu *backbone* (EfficientNet-B0) dengan satu modul CBAM setelah *backbone*.
- Tidak ada uji ketahanan derau/kompresi yang sistematis.
- Prototipe tidak *real-time*.

## 5. Metode yang Direncanakan

```mermaid
flowchart LR
    A[Audio WAV/MP3] --> B[Resample 16 kHz mono<br/>trim hening]
    B --> C[Potong 5 detik<br/>augmentasi latih<br/>normalisasi puncak]
    C --> D[Log-Mel 128 x 501<br/>3 kanal]
    D --> E[EfficientNet-B0<br/>pralatih ImageNet]
    E --> F{CBAM?}
    F -- ya --> G[CBAM]
    F -- tidak --> H
    G --> H[GAP, Dropout 0,2,<br/>Linear 1 logit]
    H --> I[Sigmoid: p AI]
```

| Tahap | Rencana |
|---|---|
| Data | Kaggle Audio Deepfake Detection (4.447 audio) + Common Voice English 26.0 (1.500 klip) dengan pasangan TTS (1.500). Rincian di [02-dataset-rencana-riset-kecil.md](02-dataset-rencana-riset-kecil.md). |
| Pembagian | ±70/15/15 berbasis pembicara (*Stratified Group K-Fold*), agar pembicara uji tidak terlihat saat latih. |
| Fitur | n_fft 1024, *window* 400 (25 ms), *hop* 160 (10 ms), 128 mel, 20–8.000 Hz, log(mel + 1e-6), standardisasi global dari data latih. |
| Model | *Baseline*: EfficientNet-B0. Usulan: EfficientNet-B0 + CBAM (r = 16, kernel 7×7) sebelum *Global Average Pooling*. |
| Pelatihan | BCEWithLogits, AdamW (lr 1e-4, *weight decay* 1e-4), *cosine annealing*, *batch* 32, maks. 30 *epoch*, *early stopping* (*patience* 7) pada EER validasi. |
| Augmentasi | Hanya data latih, untuk kedua kelas: gema, *band-pass*/*low-pass*, derau putih/pink SNR 8–30 dB. |
| Skenario | S1: latih Kaggle saja. S2: latih Kaggle + Common Voice. 2 skenario × 2 model × 3 *seed* (42, 123, 2026) = 12 pelatihan. |
| Evaluasi | Rencana metrik di [05-rencana-evaluation-metric.md](05-rencana-evaluation-metric.md). |
| Implementasi | Prototipe Gradio: unggah atau rekam audio, *sliding window* 5 detik, keluaran *Real* / *AI Generated* / Tidak yakin. |

## 6. Jadwal Rencana

| Minggu | Kegiatan |
|---|---|
| 1–2 | Studi literatur, perumusan *research gap* |
| 3–4 | Pengumpulan dan seleksi data, pembuatan pasangan TTS |
| 5 | Prapemrosesan, pembagian data |
| 6–8 | Implementasi model dan 12 kali pelatihan di Kaggle Notebook (GPU) |
| 9–10 | Evaluasi, uji statistik, analisis kesalahan |
| 11–12 | Prototipe Gradio, uji rekaman mandiri |
| 13–14 | Penulisan *draft paper* dan presentasi |

## 7. Luaran yang Diharapkan

1. Model deteksi dan *checkpoint* terbaik.
2. Laporan perbandingan *baseline* vs CBAM dan S1 vs S2.
3. Prototipe web Gradio.
4. *Draft paper* publikasi.

## Daftar Pustaka

Nomor rujukan mengikuti [daftar pustaka bersama](../REFERENSI.md).
