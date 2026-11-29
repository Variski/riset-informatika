# Dataset yang Telah Digunakan untuk Riset Kecil

Dokumen ini menjelaskan data yang **benar-benar dipakai** dalam 12 kali pelatihan dan pengujian. Rencana awalnya ada di [`UTS/02-dataset-rencana-riset-kecil.md`](../UTS/02-dataset-rencana-riset-kecil.md).

## 1. Berkas di Repo

| Berkas | Isi |
|---|---|
| [`data/split.csv`](../data/split.csv) | 7.447 audio awal: path, generator, label, grup pembicara, sumber, pasangan, subset (train/val/test) |
| [`data/trim_index.csv`](../data/trim_index.csv) | Posisi awal (`t_off`) dan panjang (`t_len`, dalam sampel 16 kHz) bagian bicara setelah pemangkasan hening |
| [`data/dataset_final.csv`](../data/dataset_final.csv) | Gabungan keduanya, ditambah durasi bicara dan kolom `dipakai` |
| [`kode/buat_dataset_final.py`](../kode/buat_dataset_final.py) | Skrip yang membuat `dataset_final.csv` dari dua berkas di atas |

Berkas audio **tidak** diunggah karena ukurannya besar dan mengikuti lisensi sumber masing-masing. Untuk mereproduksi, unduh:

1. Audio Deepfake Detection Dataset dari Kaggle [18]: `kaggle.com/datasets/adarshsingh0903/audio-deepfake-detection-dataset`
2. Common Voice English *Scripted Speech* 26.0 [20] dari Mozilla Data Collective. Nama klip (`common_voice_en_*.mp3`) tercantum di `split.csv`.
3. Pasangan TTS dibuat ulang dengan MMS-TTS, gTTS, dan Edge TTS memakai kalimat klip yang sama. Kodenya ada di notebook eksperimen.

## 2. Penyaringan

Ada 45 pasangan Common Voice (90 audio) yang dibuang karena salah satu audionya memiliki durasi bicara kurang dari 1,5 detik setelah pemangkasan hening. Total data akhir menjadi **7.357 audio**.

| Subset | Awal | Dipakai |
|---|---|---|
| Latih | 5.231 | **5.167** |
| Validasi | 1.128 | **1.114** |
| Uji | 1.088 | **1.076** |
| **Total** | 7.447 | **7.357** |

## 3. Komposisi per Generator dan Subset

| Sumber | Generator | Kelas | Latih | Val | Uji | Total |
|---|---|---|---|---|---|---|
| Kaggle | LibriTTS (`real_samples`) | *Real* | 1.666 | 326 | 282 | 2.274 |
| Kaggle | OpenAI | AI | 430 | 86 | 84 | 600 |
| Kaggle | xTTS | AI | 300 | 150 | 150 | 600 |
| Kaggle | Seed-TTS | AI | 427 | 86 | 86 | 599 |
| Kaggle | FlashSpeech | AI | 87 | 17 | 14 | 118 |
| Kaggle | VoiceBox | AI | 76 | 14 | 14 | 104 |
| Kaggle | VALL-E | AI | 64 | 13 | 18 | 95 |
| Kaggle | NaturalSpeech 3 | AI | 21 | 5 | 6 | 32 |
| Kaggle | PromptTTS 2 | AI | 18 | 3 | 4 | 25 |
| Common Voice | Rekaman asli | *Real* | 1.039 | 207 | 209 | 1.455 |
| Common Voice | MMS-TTS | AI | 198 | 46 | 46 | 290 |
| Common Voice | gTTS | AI | 216 | 34 | 47 | 297 |
| Common Voice | Edge TTS (US) | AI | 210 | 38 | 43 | 291 |
| Common Voice | Edge TTS (GB) | AI | 203 | 47 | 40 | 290 |
| Common Voice | Edge TTS (AU, IN) | AI | 212 | 42 | 33 | 287 |
| | **Total** | | **5.167** | **1.114** | **1.076** | **7.357** |

Pada skenario S1, model hanya dilatih dengan baris Kaggle (3.089 audio latih). Pada S2, model dilatih dengan semua baris latih (5.167 audio). Kedua skenario diuji pada 1.076 audio uji yang sama: 658 dari Kaggle dan 418 dari Common Voice.

Pembicara *Real* Kaggle terbagi menjadi 27 pembicara di data latih, 5 di validasi, dan 5 di uji. Tidak ada pembicara yang muncul di lebih dari satu subset.

## 4. Durasi Bicara Setelah Pemangkasan Hening

| Subset | Rata-rata | Median | Min | Maks |
|---|---|---|---|---|
| Latih | 5,64 s | 4,54 s | 1,06 s | 32,35 s |
| Validasi | 5,95 s | 4,66 s | 1,25 s | 31,04 s |
| Uji | 5,60 s | 4,77 s | 1,47 s | 36,61 s |

Model selalu menerima potongan 5 detik. Audio yang lebih pendek diulang (*repeat padding*), sedangkan audio yang lebih panjang dipotong acak saat latih dan dipotong di tengah saat uji.

## 5. Kolom `dataset_final.csv`

| Kolom | Arti |
|---|---|
| `filename` | Nama berkas audio |
| `generator` | Asal audio (`real_samples`, `cv_en_real`, atau nama generator) |
| `label`, `label_id` | `real` = 0, `fake` = 1 |
| `group` | Identitas pembicara/grup untuk pembagian data |
| `source` | `old` = Kaggle, `cv_en` = Common Voice + pasangan TTS |
| `pair` | Penghubung klip Common Voice dengan pasangan TTS-nya |
| `split` | `train`, `val`, atau `test` |
| `durasi_bicara_s` | Durasi setelah pemangkasan hening (detik) |
| `dipakai` | `True` jika dipakai dalam eksperimen |

## 6. Hasil yang Terkait dengan Data

Ringkasan hasil per *run* ada di [`hasil/results.csv`](../hasil/results.csv), dan pembahasannya di [`01-draft-paper.md`](01-draft-paper.md).
