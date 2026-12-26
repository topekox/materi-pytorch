# Analisis Kesalahan

## Learning objectives

- Mengumpulkan contoh salah tebak.
- Mengelompokkan penyebab kesalahan.

## Melihat confusion matrix dan contoh salah

```python
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

d = pd.read_csv("hasil/model-b-1-prediksi.csv")
nama = ["negatif", "netral", "positif"]
print(classification_report(d["label"], d["prediksi"], labels=[0, 1, 2], target_names=nama))
print(confusion_matrix(d["label"], d["prediksi"], labels=[0, 1, 2]))

d[d["label"] != d["prediksi"]].to_csv("salah.csv", index=False)
```

## Kelompokkan penyebabnya

Baca `salah.csv` bersama penutur asli, lalu tandai tiap baris:

| Kategori | Pertanyaan |
| --- | --- |
| Campur kode | apakah kalimat bercampur bahasa Indonesia? |
| Ejaan tidak baku | apakah penulisannya berbeda dari data latih? |
| Sindiran | apakah maknanya berlawanan dengan katanya? |
| Label keliru | apakah labelnya sendiri diperdebatkan? |
| Pemecahan token | apakah kata kunci terpecah menjadi banyak potongan? |

## Membandingkan A dan B

Cari kalimat yang salah pada A tetapi benar pada B, dan sebaliknya. Contoh nyata seperti ini membuat pembahasan hasil
jauh lebih kuat daripada angka saja.

Jika menemukan label keliru pada data uji, jangan diam-diam memperbaikinya untuk menaikkan skor. Catat, perbaiki sesuai
panduan, lalu jalankan ulang **kedua** model dan laporkan.

## Ringkasan

- Angka memberi tahu seberapa sering salah, contoh memberi tahu mengapa.
- Libatkan penutur asli.
