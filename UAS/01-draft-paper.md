# Deteksi Audio *Deepfake* Menggunakan EfficientNet-B0 dan CBAM Berbasis Log-Mel *Spectrogram*: Pengaruh *Attention* dan Keragaman Data Suara Asli

**Deva Helal Eka Variski**
Program Studi Informatika, Fakultas Ilmu Komputer, Universitas Pembangunan Nasional "Veteran" Jawa Timur

> *Draft* untuk tugas UAS. Angka hasil diambil dari [`hasil/`](../hasil/). Daftar pustaka memakai nomor di [`REFERENSI.md`](../REFERENSI.md).

---

## Abstrak

Kemajuan *text-to-speech* (TTS) dan *voice cloning* membuat audio *deepfake* makin sulit dibedakan dari suara manusia. Penelitian ini merancang detektor biner *Real* vs *AI Generated* berbasis Log-Mel *Spectrogram* dengan EfficientNet-B0 pralatih ImageNet sebagai *backbone*, lalu menambahkan *Convolutional Block Attention Module* (CBAM) pada *feature map* akhirnya. Data latih berasal dari dataset audio *deepfake* Kaggle, yang suara aslinya hanya rekaman buku audio LibriTTS. Data ini kemudian dilengkapi 1.500 klip Common Voice berbahasa Inggris beserta pasangan TTS-nya. Dua skenario data latih (S1: Kaggle; S2: Kaggle + Common Voice) dan dua model (*baseline* dan CBAM) masing-masing dilatih dengan tiga *seed*, lalu dibandingkan dengan uji-t berpasangan.

Penambahan Common Voice menaikkan proporsi suara asli Common Voice yang dikenali benar dari 5,9% menjadi 88,0% pada *baseline* (*p* = 0,0024) dan dari 2,7% menjadi 89,2% pada model CBAM (*p* = 0,0004). Namun, EER pada data uji Kaggle memburuk dari 0,105 menjadi 0,189 (*p* = 0,025) dan dari 0,073 menjadi 0,205 (*p* = 0,018). Selisih CBAM terhadap *baseline* tidak signifikan pada semua metrik dan skenario (*p* = 0,09–0,80). Hasil ini menunjukkan bahwa keragaman data suara asli jauh lebih menentukan daripada penambahan CBAM, sekaligus menunjukkan adanya *trade-off* antardomain. Model terbaik menurut EER validasi diterapkan pada prototipe web Gradio.

**Kata kunci:** audio *deepfake*, EfficientNet-B0, CBAM, Log-Mel *Spectrogram*, keragaman data, Gradio

## *Abstract*

*Advances in text-to-speech and voice cloning make audio deepfakes increasingly hard to distinguish from human speech. This study builds a binary Real vs AI-generated detector on Log-Mel spectrograms, using an ImageNet-pretrained EfficientNet-B0 backbone with a Convolutional Block Attention Module (CBAM) on its final feature map. The Kaggle audio deepfake dataset, whose real speech comes only from LibriTTS audiobooks, is extended with 1,500 English Common Voice clips and paired TTS audio. Two training scenarios and two models are each trained with three seeds and compared with paired t-tests. Adding Common Voice raises the share of real Common Voice speech correctly recognised from 5.9% to 88.0% (baseline, p = 0.0024) and from 2.7% to 89.2% (CBAM, p = 0.0004), while the Kaggle test EER worsens from 0.105 to 0.189 (p = 0.025) and from 0.073 to 0.205 (p = 0.018). CBAM shows no significant difference from the baseline (p = 0.09–0.80). Real-speech diversity therefore matters far more than the attention module, at the cost of a cross-domain trade-off. The best validation model is deployed as a Gradio web prototype.*

---

## 1. Pendahuluan

Teknologi sintesis suara kini mampu meniru suara seseorang dari sampel rekaman yang singkat [1][2]. Audio yang dibuat atau dimanipulasi dengan kecerdasan buatan seperti ini disebut audio *deepfake* [3]. Ancamannya nyata: Pindrop mencatat upaya penipuan berbasis *deepfake* naik lebih dari 1.300% sepanjang 2024 [4], dan survei McAfee menemukan seperempat responden pernah mengalami atau mengenal korban penipuan suara AI [5].

Salah satu pendekatan deteksi yang umum adalah mengubah audio menjadi *spectrogram*, lalu mengklasifikasikannya dengan CNN seperti citra [8][9]. Log-Mel *Spectrogram* banyak dipakai karena skalanya menyerupai persepsi pendengaran manusia [10][11]. EfficientNet-B0 [12] adalah CNN pralatih yang ringan. Namun Pham dkk. melaporkan EfficientNet-B0 hanya mencapai EER 48% pada ASVspoof 2019 LA, dengan masukan 64×64 dan tanpa *attention* [13]. Sementara itu, CBAM [14] terbukti membantu pada *backbone* lain, yaitu ResNet 1D [15] dan VGGish [16].

Selain arsitektur, data juga berperan besar. Firc dkk. menunjukkan peringkat detektor sangat bergantung pada dataset dan protokol [6], dan Wang dkk. menemukan detektor mutakhir sering menuduh suara manusia baru sebagai suara palsu [24]. Dataset audio *deepfake* Kaggle [18] yang dipakai di sini hanya memuat suara asli dari LibriTTS [19]. Kondisi ini berisiko membuat model mempelajari "kebersihan rekaman", bukan jejak sintesis.

Kontribusi penelitian ini adalah:

1. Integrasi EfficientNet-B0 dan CBAM pada Log-Mel *Spectrogram* 128×501, dengan studi ablasi pada tiga *seed* dan uji-t berpasangan.
2. Pengukuran pengaruh keragaman suara asli melalui dua skenario data latih yang diuji pada data uji yang sama.
3. Prototipe web Gradio yang memakai prapemrosesan yang sama dengan pengujian.

## 2. Penelitian Terkait

Pham dkk. [13] membandingkan sepuluh model *transfer learning* pada beberapa jenis *spectrogram*. *Ensemble* terbaiknya mencapai EER 3%, tetapi EfficientNet-B0 tunggal hanya 48%. Wu dkk. [15] menempatkan CBAM pada ResNet 1D ringan berbasis domain waktu dan memperoleh EER 0,55% (*development*) dan 1,94% (evaluasi) pada ASVspoof 2019 LA. Kanwal dkk. [16] mengintegrasikan CBAM ke VGGish berbasis Mel-*spectrogram* dengan EER 0,07% pada skenario LA. Gao dkk. [10] memakai Log-Mel sebagai representasi dasar dengan tambahan fitur modulasi. Mcuba dkk. [9] menunjukkan bahwa pilihan representasi memengaruhi kinerja.

Dari sisi data, Wang dkk. [24] menunjukkan bahwa pelatihan dengan data yang lebih beragam menurunkan galat lintas domain. Survei terbaru menempatkan generalisasi lintas dataset sebagai tantangan utama [1][2][7].

Belum ditemukan penelitian yang menempatkan CBAM pada EfficientNet-B0 berbasis Log-Mel dan membandingkannya langsung dengan EfficientNet-B0 tanpa CBAM, sekaligus mengukur pengaruh keragaman suara asli pada dataset Kaggle tersebut.

## 3. Metode

### 3.1 Data

| Sumber | *Real* | *AI Generated* | Keterangan |
|---|---|---|---|
| Kaggle [18] | 2.274 | 2.173 | *Real*: LibriTTS, 37 pembicara. AI: OpenAI 600, xTTS 600, Seed-TTS 599, FlashSpeech 118, VoiceBox 104, VALL-E 95, NaturalSpeech 3 32, PromptTTS 2 25 |
| Common Voice EN 26.0 [20] + pasangan TTS | 1.500 | 1.500 | 1.500 pembicara, 7 segmen logat. TTS: MMS-TTS [35], gTTS [36], Edge TTS [37], 300 per kelompok |

Klip Common Voice dipilih dengan validasi komunitas (*up vote* ≥ 2, *down vote* = 0), durasi 3–10 detik, dan maksimal 3 klip per pembicara. Setiap klip dipasangkan dengan audio TTS yang mengucapkan kalimat yang sama. Semua audio TTS dikompresi ulang ke MP3 seperti rekaman Common Voice, agar format berkas tidak menjadi pembeda kelas.

Data dibagi sekitar 70/15/15 dengan *Stratified Group K-Fold*. Grupnya adalah pembicara, dan stratifikasinya per generator. Setelah 45 pasangan Common Voice dengan durasi bicara di bawah 1,5 detik dibuang, jumlah akhirnya adalah 5.167 data latih, 1.114 validasi, dan 1.076 uji. Data uji terdiri atas 658 audio Kaggle (282 *Real*, 376 AI) dan 418 audio Common Voice (209 *Real*, 209 AI).

### 3.2 Prapemrosesan dan Fitur

Audio di-*resample* ke 16 kHz mono, hening di awal dan akhir dipangkas (librosa, `top_db` 30), lalu diambil potongan 5 detik. Saat latih posisi potongan diacak, saat validasi dan uji diambil bagian tengah, dan klip yang lebih pendek diulang. Augmentasi hanya pada data latih untuk kedua kelas, dengan peluang 0,8:

- gema dengan RT60 0,15–0,7 detik (peluang 0,4);
- *band-pass* 300–3.400 Hz (peluang 0,15) atau *low-pass* 3,5–7,5 kHz (peluang 0,3);
- derau putih/pink dengan SNR 8–30 dB (peluang 0,6).

Setelah normalisasi puncak, audio diubah menjadi Log-Mel *Spectrogram* (n_fft 1024, *window* 400, *hop* 160, 128 mel, 20–8.000 Hz, log(mel + 1e-6)), distandardisasi dengan rata-rata −3,557 dan simpangan baku 4,446 dari data latih, lalu disalin ke 3 kanal. Ukuran masukan akhirnya 3 × 128 × 501.

### 3.3 Arsitektur

```mermaid
flowchart LR
    A[Log-Mel 3x128x501] --> B[EfficientNet-B0<br/>16 blok MBConv]
    B --> C[Feature map 1280x4x16]
    C --> D[CBAM<br/>channel lalu spatial]
    D --> E[GAP] --> F[Dropout 0,2] --> G[Linear 1 logit] --> H[Sigmoid]
    C -. baseline .-> E
```

*Backbone* adalah EfficientNet-B0 torchvision dengan bobot ImageNet [28], dilatih ulang penuh. CBAM [14] terdiri atas:

- *channel attention*: *average* dan *max pooling*, lalu MLP bersama 1280 → 80 → 1280 (r = 16);
- *spatial attention*: konvolusi 7×7 pada peta *average* dan *max* antarkanal.

Kedua bagian dibuat tanpa bias. Model *baseline* memiliki 4.008.829 parameter, sedangkan model CBAM memiliki 4.213.727 parameter (+204.898; +5,1%).

### 3.4 Pelatihan dan Skenario

Konfigurasi pelatihan:

- *loss* BCEWithLogits;
- AdamW [31] (lr 1e-4, *weight decay* 1e-4) dengan *cosine annealing* [32] (T_max 30);
- *batch* 32, maksimal 30 *epoch*, AMP;
- *early stopping* dengan *patience* 7 pada EER validasi, dan *checkpoint* dengan EER validasi terendah disimpan.

Pelatihan dijalankan di Kaggle Notebook dengan GPU. Ada dua skenario:

- **S1**: latih Kaggle saja (3.089 audio).
- **S2**: latih Kaggle + Common Voice (5.167 audio).

Setiap skenario dijalankan untuk kedua model dengan *seed* 42, 123, dan 2026, sehingga totalnya 12 kali pelatihan. Kedua skenario diuji pada data uji yang sama.

### 3.5 Evaluasi

Kelas AI adalah kelas positif. Metrik yang dihitung adalah EER (utama), ROC-AUC [34], *accuracy*, *precision*, *recall*, dan *F1-score* pada ambang 0,5, serta proporsi *Real* yang dikenali benar (spesifisitas). Hasil dilaporkan sebagai rata-rata ± simpangan baku dari 3 *seed*. Perbandingan CBAM vs *baseline* dan S2 vs S1 memakai uji-t berpasangan per *seed* (signifikan jika *p* < 0,05).

## 4. Hasil dan Pembahasan

### 4.1 Kinerja pada Data Uji

**Tabel 1.** Data uji Kaggle (658 audio), rata-rata ± simpangan baku 3 *seed*.

| Skenario | Model | EER ↓ | ROC-AUC | *Accuracy* | *Precision* | *Recall* | *F1* | *Real* dikenali |
|---|---|---|---|---|---|---|---|---|
| S1 | *Baseline* | 0,105 ± 0,026 | 0,961 ± 0,021 | 0,873 ± 0,029 | 0,888 ± 0,060 | 0,899 ± 0,121 | 0,888 ± 0,037 | 0,838 ± 0,101 |
| S1 | CBAM | **0,073 ± 0,011** | **0,980 ± 0,009** | **0,903 ± 0,020** | 0,872 ± 0,028 | **0,974 ± 0,007** | **0,920 ± 0,016** | 0,809 ± 0,046 |
| S2 | *Baseline* | 0,189 ± 0,017 | 0,902 ± 0,020 | 0,821 ± 0,017 | 0,818 ± 0,015 | 0,883 ± 0,041 | 0,849 ± 0,017 | 0,738 ± 0,034 |
| S2 | CBAM | 0,205 ± 0,020 | 0,889 ± 0,025 | 0,799 ± 0,027 | 0,795 ± 0,041 | 0,879 ± 0,016 | 0,834 ± 0,018 | 0,694 ± 0,078 |

**Tabel 2.** Data uji Common Voice (418 audio), rata-rata ± simpangan baku 3 *seed*.

| Skenario | Model | EER ↓ | ROC-AUC | *Accuracy* | *Precision* | *Recall* | *F1* | *Real* dikenali |
|---|---|---|---|---|---|---|---|---|
| S1 | *Baseline* | 0,762 ± 0,070 | 0,160 ± 0,060 | 0,324 ± 0,031 | 0,383 ± 0,031 | 0,589 ± 0,101 | 0,463 ± 0,054 | 0,059 ± 0,048 |
| S1 | CBAM | 0,744 ± 0,086 | 0,193 ± 0,078 | 0,412 ± 0,026 | 0,450 ± 0,016 | 0,797 ± 0,046 | 0,575 ± 0,025 | 0,027 ± 0,014 |
| S2 | *Baseline* | 0,014 ± 0,005 | 0,997 ± 0,002 | 0,939 ± 0,018 | 0,893 ± 0,027 | 0,997 ± 0,003 | 0,942 ± 0,016 | 0,880 ± 0,033 |
| S2 | CBAM | **0,010 ± 0,007** | **0,999 ± 0,001** | **0,946 ± 0,017** | **0,903 ± 0,028** | **1,000 ± 0,000** | **0,949 ± 0,015** | **0,892 ± 0,035** |

![Suara asli Common Voice yang dikenali](../gambar/real_cv_dikenali.png)

**Gambar 1.** Proporsi suara asli Common Voice yang dikenali *Real*.

### 4.2 Pengaruh Keragaman Data Suara Asli (S2 vs S1)

**Tabel 3.** Uji-t berpasangan S2 − S1 per *seed*.

| Model | Metrik | S1 | S2 | Selisih | *p* |
|---|---|---|---|---|---|
| *Baseline* | *Real* CV dikenali | 0,059 | 0,880 | +0,821 | **0,0024** |
| *Baseline* | EER uji CV | 0,762 | 0,014 | −0,749 | **0,0033** |
| *Baseline* | EER uji Kaggle | 0,105 | 0,189 | +0,084 | **0,0254** |
| CBAM | *Real* CV dikenali | 0,027 | 0,892 | +0,864 | **0,0004** |
| CBAM | EER uji CV | 0,744 | 0,010 | −0,734 | **0,0047** |
| CBAM | EER uji Kaggle | 0,073 | 0,205 | +0,132 | **0,0176** |
| CBAM | AI Kaggle terdeteksi | 0,974 | 0,879 | −0,096 | **0,0071** |

Model S1 hampir tidak mengenali suara asli Common Voice: hanya 2,7–5,9% yang dikenali *Real*. Nilai ROC-AUC 0,16–0,19 (di bawah 0,5) menunjukkan bahwa model S1 justru memberi skor "AI" lebih tinggi pada suara asli Common Voice daripada pada audio TTS pasangannya. Ini konsisten dengan dugaan *shortcut learning*: model S1 menganggap ciri rekaman non-buku-audio (derau ruangan, mikrofon beragam, kompresi MP3) sebagai tanda AI. Temuan ini sejalan dengan Wang dkk. [24].

Penambahan Common Voice memperbaiki hal ini secara drastis dan signifikan pada kedua model. Harganya adalah EER uji Kaggle yang memburuk secara signifikan. Penurunan terbesar ada pada Seed-TTS (Gambar 2): pada model CBAM *seed* 42, deteksi Seed-TTS turun dari 98,8% menjadi 64,0% (n = 86). Proporsi *Real* LibriTTS yang dikenali hampir tidak berubah (77,7% vs 78,0%).

![Per generator](../gambar/per_generator_kaggle.png)

**Gambar 2.** Tingkat deteksi per generator pada uji Kaggle (CBAM, *seed* 42 saja). Generator dengan n kecil (PromptTTS 2 n = 4, NaturalSpeech 3 n = 6) tidak dapat disimpulkan.

### 4.3 Pengaruh CBAM (Ablasi)

**Tabel 4.** Uji-t berpasangan CBAM − *baseline* per *seed*.

| Skenario | Metrik | Selisih | *p* |
|---|---|---|---|
| S1 | EER uji Kaggle | −0,033 | 0,258 |
| S1 | EER uji CV | −0,018 | 0,798 |
| S1 | EER uji gabungan | −0,013 | 0,299 |
| S1 | *Real* CV dikenali | −0,032 | 0,428 |
| S2 | EER uji Kaggle | +0,016 | 0,093 |
| S2 | EER uji CV | −0,004 | 0,604 |
| S2 | EER uji gabungan | +0,003 | 0,204 |
| S2 | *Real* CV dikenali | +0,011 | 0,647 |

Pada S1, rata-rata EER uji Kaggle model CBAM tampak lebih baik (0,073 vs 0,105) dan simpangan bakunya lebih kecil. Namun, tidak ada selisih yang signifikan pada kedua skenario. Dengan hanya tiga pasangan *seed*, kekuatan uji rendah, sehingga hasil ini berarti "belum terbukti berbeda", bukan "terbukti sama". Satu kemungkinan penjelasannya adalah EfficientNet-B0 sudah memiliki *Squeeze-and-Excitation* (*channel attention*) di setiap blok MBConv [12][30]. Selain itu, *spatial attention* CBAM bekerja pada peta yang sangat kecil (4×16), sehingga ruang tambahannya terbatas. Dugaan ini belum diuji.

### 4.4 Pelatihan dan Model Terpilih

Model untuk prototipe dipilih dari skenario S2 dengan EER validasi terendah, yaitu CBAM *seed* 123: EER validasi 0,0807 pada *epoch* 14, berhenti pada *epoch* 21. Gambar 3 menunjukkan *loss* latih yang terus turun, sedangkan *loss* validasi naik-turun dan naik tajam di akhir. Ini tanda awal *overfitting* yang ditahan oleh *early stopping*. Waktu inferensi satu potongan 5 detik pada GPU Kaggle sekitar 10 ms untuk kedua model (rata-rata 30 kali ulang).

![Riwayat pelatihan](../gambar/riwayat_pelatihan_model_final.png)

**Gambar 3.** Riwayat pelatihan model terpilih (S2, CBAM, *seed* 123).

### 4.5 Prototipe

Prototipe Gradio menerima unggahan atau rekaman mikrofon. Prapemrosesannya sama dengan pengujian, ditambah tiga aturan:

- Audio panjang dibagi menjadi potongan 5 detik dengan geseran 2,5 detik, ditambah satu potongan yang diratakan ke ujung audio, lalu probabilitas AI dirata-rata.
- Keluarannya *Real* (≤ 0,4), *AI Generated* (≥ 0,6), atau "Tidak yakin" (di antaranya).
- Bicara di bawah 1 detik ditolak dan pengguna diminta merekam ulang.

Uji pada rekaman mandiri masih berjalan. Observasi awal pada dua rekaman HP, satu di antaranya dikirim lewat aplikasi chat, menunjukkan keduanya dinilai AI. Jumlah ini terlalu kecil untuk disimpulkan, tetapi mengarah pada keterbatasan yang sama dengan Bagian 4.2, yaitu sensitivitas terhadap kondisi rekaman dan kompresi.

## 5. Kesimpulan

1. EfficientNet-B0 + CBAM berbasis Log-Mel 128×501 berhasil dirancang dan dilatih. Pada uji Kaggle (S1), EER-nya 0,073 ± 0,011, dan pada uji Common Voice (S2), EER-nya 0,010 ± 0,007.
2. Penambahan CBAM tidak menghasilkan perbedaan yang signifikan dibanding *baseline* (*p* = 0,09–0,80) pada tiga *seed*.
3. Keragaman suara asli adalah faktor paling berpengaruh. Tanpa Common Voice, suara asli dari kondisi rekaman berbeda hampir selalu dituduh AI. Dengan Common Voice, sekitar 88–89% dikenali benar, tetapi EER uji Kaggle memburuk, terutama pada Seed-TTS.
4. Model terbaik telah diterapkan pada prototipe Gradio.

**Keterbatasan dan saran:**

- Hanya 3 *seed*, sehingga kekuatan uji rendah.
- Hanya bahasa Inggris.
- Belum ada uji ketahanan kompresi atau *replay* yang sistematis.
- Belum diuji pada dataset lain seperti ASVspoof [25].
- Penelitian lanjutan dapat menambah *seed*, mencoba posisi CBAM di dalam *backbone*, menambah augmentasi kompresi (misalnya MP3/Opus), dan menyeimbangkan bobot domain agar *trade-off* berkurang.

## Ketersediaan Data dan Kode

- Daftar berkas dan pembagian data: [`data/split.csv`](../data/split.csv).
- Hasil per *run* dan riwayat pelatihan: [`hasil/`](../hasil/).
- Notebook eksperimen dan demo: [`kode/`](../kode/).

Berkas audio tidak disertakan dan dapat diunduh dari sumber aslinya [18][20].

## Daftar Pustaka

Lihat [`REFERENSI.md`](../REFERENSI.md). Rujukan yang dipakai dalam *draft* ini: [1]–[16], [18]–[20], [24], [25], [28], [30]–[32], [34]–[37].
