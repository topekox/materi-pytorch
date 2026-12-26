# Membagi Data

## Learning objectives

- Memahami peran data latih, validasi, dan uji.
- Membagi data berlabel secara seimbang antar kelas.
- Mencegah kebocoran data.

## Tiga bagian

| Bagian | Porsi umum | Kegunaan |
| --- | --- | --- |
| Latih | 80% | model belajar |
| Validasi | 10% | memilih epoch dan hyperparameter |
| Uji | 10% | penilaian akhir, dipakai paling terakhir |

Konsepnya sama dengan [Split Data](../pytorch-workflow/split-data.md).

## Membagi data berlabel

Siapkan `ledo_label.csv` berkolom `text` dan `label` (lihat [Pelabelan](pelabelan.md) untuk cara membuat labelnya).
`stratify` menjaga perbandingan kelas tetap mirip di ketiga bagian.

```python
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("ledo_label.csv").drop_duplicates(subset="text")
latih, sisa = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)
val, uji = train_test_split(sisa, test_size=0.5, stratify=sisa["label"], random_state=42)

latih.to_csv("ledo_label_train.csv", index=False)
val.to_csv("ledo_label_val.csv", index=False)
uji.to_csv("ledo_label_test.csv", index=False)
```

## Kebocoran data

**Kebocoran** terjadi jika model sempat melihat data uji sebelum penilaian. Hasilnya tampak bagus, padahal semu.
Korpus adaptasi juga tidak boleh memuat kalimat validasi dan uji, meskipun tanpa label.

```python
import random

dilarang = {t.strip().lower() for t in pd.concat([val, uji])["text"]}
with open("ledo_korpus.txt", encoding="utf-8") as f:
    korpus = [k for k in f.read().splitlines() if k.strip().lower() not in dilarang]

random.seed(42)
random.shuffle(korpus)
batas = int(0.95 * len(korpus))
for nama, isi in [("ledo_train.txt", korpus[:batas]), ("ledo_val.txt", korpus[batas:])]:
    with open(nama, "w", encoding="utf-8") as f:
        f.write("\n".join(isi))
```

Jika banyak kalimat berasal dari satu cerita, kalimat yang mirip bisa tersebar ke latih dan uji. Pertimbangkan membagi
berdasarkan sumber, bukan per kalimat.

## Ringkasan

- Data uji disimpan untuk penilaian akhir.
- Gunakan `stratify` untuk menjaga perbandingan kelas.
- Keluarkan kalimat validasi dan uji dari korpus adaptasi.
