# Membandingkan Model

## Learning objectives

- Membandingkan model A dan B dengan adil.
- Melaporkan rata-rata dari beberapa *seed*.

## Mengapa beberapa seed?

Classifier diisi acak dan urutan data diacak, sehingga hasil berubah antar percobaan. Selisih kecil dari satu kali
percobaan bisa saja kebetulan. Jalankan minimal tiga *seed*, lebih banyak jika datamu kecil.

## Menghitung ringkasan

```python
import pandas as pd
from sklearn.metrics import f1_score

for nama in ["model-a", "model-b"]:
    skor = []
    for seed in [1, 2, 3]:
        d = pd.read_csv(f"hasil/{nama}-{seed}-prediksi.csv")
        skor.append(f1_score(d["label"], d["prediksi"], average="macro"))
    s = pd.Series(skor)
    print(nama, "rata-rata:", s.mean(), "simpangan baku:", s.std())
```

## Tabel laporan

Diisi **setelah** percobaan dijalankan:

| Model | Accuracy | Precision | Recall | Macro F1 |
| --- | --- | --- | --- | --- |
| A | | | | |
| B | | | | |

## Menafsirkan

| Temuan | Kesimpulan yang wajar |
| --- | --- |
| B lebih tinggi secara konsisten | adaptasi membantu pada data ini |
| Selisih lebih kecil dari variasi antar seed | belum ada bukti perbedaan |
| B lebih rendah | periksa mutu dan ukuran korpus, serta overfitting |

Jangan menggeneralisasi ke semua tugas atau dialek. Kesimpulan berlaku untuk data dan tugas yang diuji. Untuk mencatat
banyak percobaan, lihat [Experiment Tracking](../pytorch-experiment-tracking/apa-itu-experiment-tracking.md).

## Ringkasan

- Laporkan rata-rata dan simpangan baku.
- Kesimpulan harus sebatas bukti.
