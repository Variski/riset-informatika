---
marp: true
paginate: true
size: 16:9
title: Deteksi Audio Deepfake — EfficientNet-B0 + CBAM
style: |
  section { font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 28px; color: #1E293B; background: #F7FAF9; padding: 56px 72px; }
  h1 { color: #123B3C; font-size: 46px; }
  h2 { color: #123B3C; font-size: 38px; margin-bottom: 18px; }
  strong { color: #0F766E; }
  table { font-size: 21px; }
  th { background: #123B3C; color: #fff; }
  section.judul { background: #123B3C; color: #E8F1EF; }
  section.judul h1 { color: #fff; font-size: 52px; }
  section.judul p { color: #CFE3DF; }
  .kecil { font-size: 18px; color: #5B6B7B; }
  img[alt~="tengah"] { display: block; margin: 0 auto; }
---

<!-- _class: judul -->
<!-- _paginate: false -->

# Deteksi Audio *Deepfake* Menggunakan EfficientNet-B0 dan CBAM Berbasis Log-Mel *Spectrogram*

Pengaruh *attention* dan keragaman data suara asli

Deva Helal Eka Variski · 23081010313
Informatika, UPN "Veteran" Jawa Timur

---

## Masalah

- TTS dan *voice cloning* bisa meniru suara dari sampel singkat [1][2].
- Upaya penipuan berbasis *deepfake* naik lebih dari **1.300%** sepanjang 2024 [4].
- Seperempat responden survei McAfee pernah mengalami atau mengenal korban penipuan suara AI [5].
- Telinga manusia mudah tertipu, jadi dibutuhkan **detektor otomatis**.

---

## Research Gap

| Celah | Yang dilakukan |
|---|---|
| EfficientNet-B0 hanya EER 48% (64×64, tanpa *attention*) [13] | Log-Mel 128×501 + CBAM |
| CBAM terbukti pada ResNet 1D dan VGGish [15][16], belum pada EfficientNet-B0 | Ablasi *baseline* vs CBAM |
| Hasil sering dari satu kali latih | 3 *seed* + uji-t berpasangan |
| Suara asli Kaggle hanya buku audio LibriTTS [18][19] | Tambah Common Voice (S1 vs S2) |

---

## Data

| Sumber | *Real* | AI |
|---|---|---|
| Kaggle [18] | 2.274 (LibriTTS, 37 pembicara) | 2.173 (8 generator) |
| Common Voice EN 26.0 [20] + pasangan TTS | 1.455 | 1.455 (MMS, gTTS, Edge TTS) |

- Dibagi per pembicara: **5.167** latih, **1.114** validasi, **1.076** uji.
- Uji = 658 Kaggle + 418 Common Voice.
- 45 pasangan dengan durasi bicara < 1,5 detik dibuang.

---

## Metode

![tengah w:1150](../gambar/pipeline.png)

- 16 kHz mono, potongan 5 detik, augmentasi gema/filter/derau (hanya latih).
- Log-Mel: 128 mel, 20–8.000 Hz, *window* 25 ms, *hop* 10 ms.
- CBAM: MLP 1280→80→1280 + konvolusi 7×7, **+204.898 parameter** (+5,1%).
- AdamW 1e-4, *cosine*, *batch* 32, maks. 30 *epoch*, *early stopping* pada EER validasi.

---

## Skenario dan Evaluasi

| | S1 | S2 |
|---|---|---|
| Data latih | Kaggle (3.089) | Kaggle + Common Voice (5.167) |
| Model | *Baseline*, CBAM | *Baseline*, CBAM |
| *Seed* | 42, 123, 2026 | 42, 123, 2026 |

- 2 × 2 × 3 = **12 kali pelatihan**, diuji pada data uji yang sama.
- Metrik utama: **EER**. Metrik lain: ROC-AUC, *accuracy*, *precision*, *recall*, F1, *Real* dikenali.
- Uji-t berpasangan per *seed*, signifikan jika *p* < 0,05.

---

## Temuan 1: Data Suara Asli Paling Menentukan

![tengah w:820](../gambar/real_cv_dikenali.png)

Suara asli Common Voice yang dikenali: **5,9% → 88,0%** (*baseline*, *p* = 0,0024) dan **2,7% → 89,2%** (CBAM, *p* = 0,0004).

---

## Kenapa S1 Gagal? *Shortcut Learning*

- ROC-AUC S1 pada uji Common Voice hanya **0,16–0,19** (di bawah 0,5).
- Artinya model S1 memberi skor "AI" lebih tinggi pada suara asli Common Voice daripada pada audio TTS-nya.
- Dugaan: model belajar "rekaman bersih ala buku audio = asli". Derau ruangan, mikrofon beragam, dan MP3 malah dianggap tanda AI.
- Temuan ini sejalan dengan Wang dkk. [24].

---

## Temuan 2: Ada *Trade-off*

<div style="display:flex;gap:24px;align-items:center">
<img src="../gambar/eer_kaggle.png" style="width:620px">
<div>

- EER uji Kaggle memburuk: **0,105 → 0,189** (*p* = 0,025) dan **0,073 → 0,205** (*p* = 0,018).
- Penurunan terbesar pada **Seed-TTS**: 98,8% → 64,0% terdeteksi (CBAM, *seed* 42).

</div>
</div>

---

## Temuan 3: CBAM Belum Terbukti Lebih Baik

| Skenario | EER uji Kaggle (*baseline* → CBAM) | *p* |
|---|---|---|
| S1 | 0,105 → 0,073 | 0,258 |
| S2 | 0,189 → 0,205 | 0,093 |

- Tidak signifikan di semua metrik dan skenario (*p* = 0,09–0,80).
- Dugaan: EfficientNet-B0 sudah punya *Squeeze-and-Excitation*, dan *feature map* 4×16 terlalu kecil untuk *spatial attention*. Dugaan ini belum diuji.

---

## Model Terpilih dan Prototipe

<div style="display:flex;gap:24px;align-items:center">
<img src="../gambar/riwayat_pelatihan_model_final.png" style="width:720px">
<div>

- S2 + CBAM *seed* 123, EER validasi **0,0807** (*epoch* 14).
- Gradio: unggah/rekam, potongan 5 s geser 2,5 s, keluaran *Real* / *AI* / Tidak yakin.

</div>
</div>

---

## Kesimpulan

1. EfficientNet-B0 + CBAM berbasis Log-Mel berhasil dibangun. EER-nya **0,073** pada uji Kaggle (S1) dan **0,010** pada uji Common Voice (S2).
2. CBAM **tidak signifikan** dibanding *baseline* pada tiga *seed*.
3. **Keragaman suara asli** paling berpengaruh, tetapi menimbulkan *trade-off* domain.
4. Saran: tambah *seed*, augmentasi kompresi (MP3/Opus), uji ASVspoof, dan uji rekaman mandiri yang lebih banyak.

---

<!-- _class: judul -->

# Terima kasih

Kode, data, dan hasil:
repo GitHub riset-informatika (folder `kode/`, `data/`, `hasil/`)

<p class="kecil">Daftar pustaka: REFERENSI.md</p>
