# Research Mind Map

GitHub menampilkan diagram Mermaid di bawah ini secara langsung. Versi gambar ada di [`gambar/mind_map.png`](../gambar/mind_map.png).

```mermaid
mindmap
  root((Deteksi Audio Deepfake<br/>EfficientNet-B0 + CBAM))
    Masalah
      TTS dan voice cloning makin mirip manusia
      Penipuan suara AI meningkat
      Telinga manusia mudah tertipu
      Data suara asli Kaggle seragam
    Data
      Kaggle 4.447 audio
        Real LibriTTS 37 pembicara
        8 generator TTS
      Common Voice EN 1.500 klip
        7 segmen logat
      Pasangan TTS 1.500
        MMS-TTS, gTTS, Edge TTS
      Split per pembicara 70/15/15
    Fitur
      16 kHz mono, trim hening
      Potongan 5 detik
      Log-Mel 128 x 501
      Augmentasi gema, filter, derau
    Model
      Baseline EfficientNet-B0
        Pralatih ImageNet
        Fine-tuning penuh
      Usulan + CBAM
        Channel attention
        Spatial attention
        +204.898 parameter
    Eksperimen
      S1 latih Kaggle
      S2 latih Kaggle + Common Voice
      3 seed 42, 123, 2026
      12 kali pelatihan
    Evaluasi
      EER metrik utama
      ROC-AUC
      Accuracy, Precision, Recall, F1
      Real dikenali, AI terdeteksi
      Uji-t berpasangan
      Analisis per generator
    Penerapan
      Prototipe Gradio
      Sliding window 5 detik
      Zona Tidak yakin 0,4 - 0,6
      Uji rekaman mandiri
```

## Cara Membaca

Pusat peta adalah topik riset. Tujuh cabang mengikuti alur penelitian: masalah, data, fitur, model, eksperimen, evaluasi, dan penerapan. Setiap cabang dijelaskan lebih rinci di dokumen lain:

| Cabang | Dokumen |
|---|---|
| Masalah | [01-proposal-penelitian.md](01-proposal-penelitian.md) |
| Data | [02-dataset-rencana-riset-kecil.md](02-dataset-rencana-riset-kecil.md) |
| Celah penelitian | [03-research-gap.md](03-research-gap.md) |
| Evaluasi | [05-rencana-evaluation-metric.md](05-rencana-evaluation-metric.md) |
