# Kelas Tidak Seimbang

## Learning objectives

- Mengenali data yang tidak seimbang.
- Memahami mengapa accuracy bisa menipu.
- Menerapkan bobot kelas pada *loss*.

## Model yang malas

Misalkan dari 100 ulasan, 90 positif dan 10 negatif. Sebuah model selalu menjawab "positif" tanpa membaca apa pun.

```python
asli = [1] * 90 + [0] * 10       # 1 positif, 0 negatif
tebak = [1] * 100

def f1(kelas):
    tp = sum(a == kelas and t == kelas for a, t in zip(asli, tebak))
    fp = sum(a != kelas and t == kelas for a, t in zip(asli, tebak))
    fn = sum(a == kelas and t != kelas for a, t in zip(asli, tebak))
    return 2 * tp / (2 * tp + fp + fn)

accuracy = sum(a == t for a, t in zip(asli, tebak)) / len(asli)
print("Accuracy  :", accuracy)
print("F1 positif:", round(f1(1), 3))
print("F1 negatif:", f1(0))
print("Macro F1  :", round((f1(1) + f1(0)) / 2, 3))
```

```text title="Output"
Accuracy  : 0.9
F1 positif: 0.947
F1 negatif: 0.0
Macro F1  : 0.474
```

Accuracy 90% terlihat bagus, padahal tidak satu pun ulasan negatif ditemukan. **Macro F1** memperlihatkan masalah itu,
karena setiap kelas dihitung sama penting.

## Langkah pertama: hitung

```python
from collections import Counter

label = [2] * 50 + [0] * 20 + [1] * 30
print(sorted(Counter(label).items()))
```

```text title="Output"
[(0, 20), (1, 30), (2, 50)]
```

## Pilihan penanganan

| Cara | Kelebihan | Kekurangan |
| --- | --- | --- |
| Menambah data kelas kecil | paling baik | perlu waktu dan biaya |
| **Bobot kelas** | mudah, data tidak berubah | bobot terlalu besar bisa membuat training tidak stabil |
| *Oversampling* (menggandakan kelas kecil) | mudah | bisa menghafal contoh yang sama |
| *Undersampling* (mengurangi kelas besar) | cepat | membuang data |

Mulai tanpa penanganan sebagai pembanding, lalu coba bobot kelas.

## Bobot kelas

Kesalahan pada kelas kecil dibuat lebih "mahal":

$$
w_c = \frac{N}{K \times n_c}
$$

$N$ adalah jumlah data, $K$ jumlah kelas, dan $n_c$ jumlah data pada kelas $c$.

```python
n = Counter(label)
bobot = [round(len(label) / (3 * n[c]), 3) for c in range(3)]
print(bobot)
```

```text title="Output"
[1.667, 1.111, 0.667]
```

Kelas negatif (20 data) mendapat bobot terbesar, dan positif (50 data) terkecil.

## Memasang bobot pada Trainer

`Trainer` tidak memiliki argumen bobot kelas, jadi kita ganti cara menghitung *loss*-nya.

```python
from torch.nn.functional import cross_entropy
from transformers import Trainer

class TrainerBerbobot(Trainer):
    def __init__(self, *args, bobot, **kwargs):
        super().__init__(*args, **kwargs)
        self.bobot = bobot

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        target = inputs.pop("labels")
        keluaran = model(**inputs)
        w = self.bobot.to(keluaran.logits.device, keluaran.logits.dtype)
        loss = cross_entropy(keluaran.logits, target, weight=w)
        return (loss, keluaran) if return_outputs else loss
```

## Aturan penting

- Hitung bobot dari data **latih** saja.
- *Oversampling* dilakukan **setelah** data dibagi, dan hanya pada data latih. Jika dilakukan sebelumnya, salinan kalimat
  yang sama bisa masuk ke data uji.
- Biarkan data validasi dan uji sesuai sebaran aslinya.

## Ringkasan

- Accuracy bisa tinggi walau satu kelas tidak pernah ditebak.
- Gunakan macro F1 dan lihat nilai per kelas.
- Bobot kelas adalah penanganan yang mudah dicoba lebih dulu.
