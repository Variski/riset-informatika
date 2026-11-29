# Dataset Rencana Riset Kecil

Dokumen ini berisi **rencana** data yang akan dipakai. Data yang benar-benar terpakai setelah penyaringan ada di [`UAS/02-dataset-riset-kecil.md`](../UAS/02-dataset-riset-kecil.md).

## 1. Sumber Data

| Sumber | Kelas | Jumlah | Keterangan | Lisensi/akses |
|---|---|---|---|---|
| Audio Deepfake Detection Dataset, Kaggle [18] | *Real* | 2.274 | Suara baca LibriTTS [19], 37 pembicara | Unduh dari Kaggle |
| Audio Deepfake Detection Dataset, Kaggle [18] | *AI Generated* | 2.173 | 8 generator TTS modern | Unduh dari Kaggle |
| Common Voice English *Scripted Speech* 26.0 [20] | *Real* | 1.500 | 1.500 pembicara, 7 segmen logat | Mozilla Data Collective |
| Pasangan TTS buatan peneliti | *AI Generated* | 1.500 | Kalimat sama dengan klip Common Voice | Dibuat dengan MMS-TTS [35], gTTS [36], Edge TTS [37] |
| **Total** | | **7.447** | 3.774 *Real*, 3.673 *AI Generated* | |

Komposisi generator Kaggle: OpenAI 600, xTTS 600, Seed-TTS 599, FlashSpeech 118, VoiceBox 104, VALL-E 95, NaturalSpeech 3 32, PromptTTS 2 25.

## 2. Alasan Menambah Common Voice

Semua suara asli Kaggle adalah rekaman buku audio yang bersih. Model yang hanya dilatih dengan data ini berisiko menganggap "rekaman bersih" sebagai ciri suara asli. Akibatnya, rekaman HP dari ruangan biasa bisa dituduh AI. Common Voice dipilih karena direkam sukarelawan dengan banyak logat, mikrofon, dan ruangan.

## 3. Rencana Seleksi Common Voice

| Kriteria | Nilai | Tujuan |
|---|---|---|
| Validasi komunitas | *up vote* ≥ 2, *down vote* = 0 | Hanya klip yang disetujui |
| Panjang kalimat | ≥ 4 kata | Ucapan cukup panjang |
| Durasi klip | 3–10 detik | Sesuai masukan 5 detik |
| Pemakaian kalimat | Satu kalimat dipakai sekali | Variasi teks |
| Klip per pembicara | Maks. 3, digilir | Tidak didominasi satu orang |
| Keseimbangan | Logat dan jenis kelamin digilir | Komposisi merata |
| Jumlah akhir | 1.500 klip | Setara skala Kaggle |

Tujuh segmen logat: South Asian, Australian, Irish, Scottish, American English (Female), Malaysian, Southern American.

## 4. Rencana Pasangan TTS

Setiap klip Common Voice dibacakan ulang oleh TTS dengan kalimat yang sama. Dengan begitu, perbedaan yang dipelajari model berasal dari cara suara dibuat, bukan dari isi kalimat.

| Kelompok | Suara | Jumlah |
|---|---|---|
| MMS-TTS (facebook/mms-tts-eng) | 1 suara | 300 |
| gTTS | aksen US, UK, AU, IN, CA | 300 |
| Edge TTS (US) | Guy, Jenny, Aria | 300 |
| Edge TTS (GB) | Ryan, Sonia | 300 |
| Edge TTS (AU, IN) | Natasha, William, Neerja, Prabhat | 300 |

Kecepatan bicara divariasikan 0,9×, 1,0×, dan 1,1×. Semua audio TTS dikompresi ulang ke MP3, sama seperti rekaman Common Voice, agar format berkas tidak menjadi pembeda kelas.

## 5. Rencana Pembagian Data

- Proporsi sekitar 70% latih, 15% validasi, 15% uji dengan *Stratified Group K-Fold*.
- Grup = pembicara, sehingga satu pembicara hanya muncul di satu subset.
- Audio TTS selalu ikut subset klip Common Voice pasangannya.
- Stratifikasi per generator, agar setiap subset memuat semua generator.

| Sumber | Kelas | Latih | Validasi | Uji | Total |
|---|---|---|---|---|---|
| Kaggle | *Real* | 1.666 | 326 | 282 | 2.274 |
| Kaggle | *AI Generated* | 1.423 | 374 | 376 | 2.173 |
| Common Voice EN | *Real* | 1.071 | 214 | 215 | 1.500 |
| Common Voice EN | *AI Generated* | 1.071 | 214 | 215 | 1.500 |
| **Total** | | **5.231** | **1.128** | **1.088** | **7.447** |

Jumlah ini sebelum penyaringan durasi bicara minimum (direncanakan: buang pasangan Common Voice yang durasi bicaranya < 1,5 detik setelah pemangkasan hening).

## 6. Data Primer (Rencana)

Untuk menguji prototipe, direncanakan 30–60 audio per kelas:

- *Real*: rekaman bahasa Inggris dari peneliti dan 3–5 rekan, dengan izin, memakai HP dan ruangan berbeda.
- *AI Generated*: kalimat yang sama dari layanan yang tidak dipakai saat pelatihan, misalnya ElevenLabs dan CapCut, termasuk *voice cloning*.

Data primer hanya untuk pengujian, tidak dipakai melatih model. Karena jumlahnya kecil, hasilnya bersifat indikatif.

## 7. Etika dan Penyimpanan

- Berkas audio tidak diunggah ke repo ini karena ukurannya besar dan mengikuti lisensi masing-masing sumber. Repo hanya menyimpan daftar berkas dan pembagiannya.
- Rekaman suara rekan hanya dipakai dengan izin dan tidak dipublikasikan.
