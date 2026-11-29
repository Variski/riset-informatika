# Rencana Evaluation Metric

## 1. Kelas Positif dan Confusion Matrix

Kelas *AI Generated* diperlakukan sebagai kelas positif (label 1). Kelas *Real* adalah negatif (label 0).

| | Diprediksi *AI Generated* | Diprediksi *Real* |
|---|---|---|
| **Sebenarnya *AI Generated*** | TP (AI terdeteksi) | FN (AI lolos) |
| **Sebenarnya *Real*** | FP (suara asli dituduh AI) | TN (suara asli dikenali) |

## 2. Metrik yang Direncanakan

| No | Metrik | Rumus | Ambang | Peran |
|---|---|---|---|---|
| 1 | **EER** (*Equal Error Rate*) | Nilai saat FAR = FRR | Tidak bergantung ambang | **Metrik utama**; dipakai juga untuk *early stopping* dan pemilihan *checkpoint* |
| 2 | ROC-AUC [34] | Luas di bawah kurva ROC | Tidak bergantung ambang | Kemampuan memisahkan dua kelas |
| 3 | *Accuracy* | (TP + TN) / semua | 0,5 | Gambaran umum |
| 4 | *Precision* | TP / (TP + FP) | 0,5 | Ketepatan tuduhan "AI" |
| 5 | *Recall* / AI terdeteksi | TP / (TP + FN) | 0,5 | Seberapa banyak audio AI tertangkap |
| 6 | *F1-score* | 2 · P · R / (P + R) | 0,5 | Keseimbangan *precision* dan *recall* |
| 7 | *Real* dikenali (spesifisitas) | TN / (TN + FP) | 0,5 | Seberapa banyak suara asli tidak dituduh AI |

Definisi EER:

- FAR (*False Acceptance Rate*) = proporsi audio AI yang lolos sebagai *Real*.
- FRR (*False Rejection Rate*) = proporsi suara asli yang dituduh AI.
- Ambang digeser dari 0 sampai 1. EER adalah nilai saat FAR dan FRR sama besar. Makin kecil makin baik.

## 3. Alasan Pemilihan

1. **EER sebagai metrik utama** karena dipakai pada tantangan ASVspoof [25] dan penelitian pembanding [13][15][16], sehingga hasil bisa dibandingkan. EER juga tidak bergantung pada satu ambang.
2. **Metrik per kelas dipisah** karena dua jenis kesalahan berdampak berbeda. Meloloskan audio AI berbahaya untuk keamanan, sedangkan menuduh suara asli sebagai AI merugikan orang yang tidak bersalah.
3. ***Accuracy* tidak dipakai sendirian** karena bisa menipu bila komposisi kelas tidak seimbang.

## 4. Data Uji

Metrik dihitung terpisah pada:

- **Uji Kaggle**: pembicara LibriTTS dan generator Kaggle yang tidak dipakai saat latih.
- **Uji Common Voice**: pembicara Common Voice dan pasangan TTS-nya yang tidak dipakai saat latih.
- **Gabungan** keduanya.

Pemisahan ini penting agar kinerja di satu domain tidak menutupi kegagalan di domain lain. Setiap audio uji diwakili satu potongan tengah 5 detik.

## 5. Analisis Statistik

- Setiap metrik dilaporkan sebagai rata-rata ± simpangan baku dari 3 *seed* (42, 123, 2026).
- **CBAM vs *baseline***: uji-t berpasangan per *seed* pada skenario yang sama.
- **S2 vs S1**: uji-t berpasangan per *seed* pada model yang sama.
- Signifikan jika *p* < 0,05. Karena hanya 3 pasangan, besar dan konsistensi selisih per *seed* juga dilaporkan.

## 6. Analisis Tambahan

- Tingkat deteksi per generator, untuk melihat generator yang paling sulit.
- Proporsi *Real* dikenali di uji Kaggle vs uji Common Voice, untuk melihat pengaruh kondisi rekaman.
- Waktu pelatihan dan waktu inferensi per audio.
- Uji prototipe pada data primer: proporsi benar per kelas, proporsi "Tidak yakin", dan ROC-AUC. Hasilnya dilaporkan sebagai indikatif.

## 7. Aturan Penting

- Ambang dan *checkpoint* dipilih dari data **validasi**, tidak pernah dari data uji.
- Data uji hanya dipakai sekali di akhir untuk pelaporan.
