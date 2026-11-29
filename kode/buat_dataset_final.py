"""Membuat data/dataset_final.csv dari data/split.csv dan data/trim_index.csv.

Aturan: pasangan Common Voice (asli + TTS) dibuang jika salah satu audionya
memiliki durasi bicara < 1,5 detik setelah pemangkasan hening (librosa top_db 30).
Hasil: 7.357 audio (latih 5.167, validasi 1.114, uji 1.076).
"""
import pandas as pd

SR = 16000
split = pd.read_csv("data/split.csv")
trim = pd.read_csv("data/trim_index.csv")
d = split.merge(trim, on="filepath")
d["durasi_bicara_s"] = (d.t_len / SR).round(3)

pendek = d[(d.source == "cv_en") & (d.durasi_bicara_s < 1.5)]
pasangan_dibuang = set(pendek.pair)
d["dipakai"] = ~((d.source == "cv_en") & d.pair.isin(pasangan_dibuang))

kolom = ["filename", "generator", "label", "label_id", "group", "source", "pair", "split", "durasi_bicara_s", "dipakai"]
d[kolom].to_csv("data/dataset_final.csv", index=False)

print("Pasangan dibuang:", len(pasangan_dibuang))
print(d[d.dipakai].groupby("split").size())
