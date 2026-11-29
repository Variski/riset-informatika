# Research Gap

## 1. Penelitian Terdahulu yang Paling Dekat

| No | Peneliti | Metode | Hasil | Celah |
|---|---|---|---|---|
| 1 | Pham dkk. (2024) [13] | *Spectrogram* (STFT, CQT, *wavelet*), *transfer learning* 10 model, *ensemble* | *Ensemble* terbaik EER 3% (ASVspoof 2019 LA); EfficientNet-B0 tunggal EER 48% | EfficientNet-B0 tanpa *attention*; masukan hanya 64×64 |
| 2 | Wu dkk. (2025) [15] | ResNet 1D ringan + CBAM, fitur domain waktu | EER 0,55% (dev) dan 1,94% (eval) pada ASVspoof 2019 LA | CBAM pada ResNet 1D, bukan CNN 2D berbasis *spectrogram* |
| 3 | Kanwal dkk. (2024) [16] | VGGish + CBAM, Mel-*spectrogram* | EER 0,07% (LA) dan 0,52% (PA) pada ASVspoof 2019 | *Backbone* VGGish; CBAM pada EfficientNet-B0 belum dikaji |
| 4 | Gao dkk. (2021) [10] | Log-Mel + fitur modulasi 2D-DCT, CNN | t-DCF turun sekitar 14% pada ASVspoof 2019 | Fokus rekayasa fitur, tanpa *attention* |
| 5 | Mcuba dkk. (2023) [9] | MFCC, Mel, *chromagram*, *spectrogram*; CNN dan VGG-16 | Pilihan representasi memengaruhi kinerja | Belum memakai *attention* |
| 6 | Wang dkk. (2025) [24] | Dataset AUDETER (±3 juta klip) | Detektor mutakhir banyak *false positive* pada suara manusia baru; data beragam menurunkan galat lintas domain 44,1–51,6% | Menegaskan perlunya data suara asli yang beragam |
| 7 | Firc dkk. (2025) [6] | Kerangka evaluasi detektor | Peringkat detektor sangat bergantung dataset dan protokol | Hasil satu dataset tidak cukup |

Ringkasan lengkap 10 penelitian ada di Tabel 2.1 naskah skripsi.

## 2. Celah yang Diisi

**Gap 1: arsitektur.** EfficientNet-B0 sudah diuji untuk deteksi audio *deepfake*, tetapi tanpa *attention* dan dengan masukan beresolusi rendah [13]. CBAM sudah terbukti pada ResNet dan VGGish [15][16]. Belum ditemukan penelitian yang menempatkan CBAM pada EfficientNet-B0 berbasis Log-Mel dan membandingkannya langsung dengan EfficientNet-B0 tanpa CBAM pada konfigurasi yang sama.

**Gap 2: evaluasi yang jujur.** Banyak studi melaporkan satu kali pelatihan. Kontribusi modul tambahan jarang diukur dengan studi ablasi pada beberapa *seed* dan uji statistik. Penelitian ini memakai 3 *seed* dan uji-t berpasangan.

**Gap 3: data suara asli yang seragam.** Dataset Kaggle hanya berisi suara asli LibriTTS yang bersih [18][19]. Risiko *shortcut learning* dari data seperti ini disorot oleh [24] dan [6], tetapi jarang diukur langsung pada dataset Kaggle tersebut. Penelitian ini membandingkan dua skenario data latih (dengan dan tanpa Common Voice) pada data uji yang sama.

**Gap 4: penerapan.** Banyak model berhenti di angka metrik. Penelitian ini menyediakan prototipe Gradio dan menguji rekaman di luar dataset.

## 3. Posisi Penelitian

```mermaid
quadrantChart
    title Posisi penelitian (ilustrasi kualitatif)
    x-axis Backbone berat --> Backbone ringan
    y-axis Tanpa attention --> Dengan attention
    quadrant-1 Ringan + attention
    quadrant-2 Berat + attention
    quadrant-3 Berat tanpa attention
    quadrant-4 Ringan tanpa attention
    Pham 2024 EfficientNet-B0: [0.8, 0.15]
    Kanwal 2024 VGGish+CBAM: [0.3, 0.8]
    Wu 2025 ResNet1D+CBAM: [0.75, 0.75]
    Penelitian ini B0+CBAM: [0.85, 0.85]
```

Posisi titik di atas hanya ilustrasi kualitatif, bukan hasil pengukuran.

## 4. Pertanyaan yang Terbuka (di luar cakupan)

- Generalisasi ke dataset publik lain seperti ASVspoof [25].
- Ketahanan terhadap kompresi, misalnya pesan suara aplikasi chat, dan serangan *replay*.
- *Backbone* lain (EfficientNet-B1–B7, *transformer*) dan posisi CBAM lain.
