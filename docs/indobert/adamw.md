# AdamW

## Learning objectives

- Memahami gagasan Adam dan *weight decay*.
- Mengetahui arti huruf W pada AdamW.
- Memakai AdamW di PyTorch dan `Trainer`.

## Dari SGD ke AdamW

Optimizer mengubah bobot berdasarkan gradien. Perkembangannya bisa diringkas begini:

| Optimizer | Gagasan |
| --- | --- |
| SGD | melangkah searah gradien, besar langkah mengikuti gradien |
| Adam | mengingat gradien sebelumnya dan menyesuaikan langkah **tiap parameter** |
| AdamW | Adam dengan *weight decay* yang dipisahkan |

### Dua ingatan Adam

1. **Rata-rata gradien**: arah umum akhir-akhir ini, sehingga langkah tidak mudah berbelok karena satu batch yang aneh.
2. **Rata-rata kuadrat gradien**: seberapa besar gradien biasanya. Parameter dengan gradien besar diperkecil langkahnya.

Ini berguna untuk BERT, yang punya lebih dari 100 juta parameter dengan besar gradien berbeda-beda.

## Weight decay

Model yang bobotnya sangat besar cenderung terlalu mengikuti data latih. **Weight decay** mengecilkan bobot sedikit demi
sedikit pada setiap langkah, sehingga membantu mengurangi *overfitting*.

```python
lr, decay = 0.1, 0.01
bobot = 5.0

for langkah in range(1, 4):
    bobot = bobot - lr * decay * bobot      # hanya bagian weight decay
    print(langkah, round(bobot, 6))
```

```text title="Output"
1 4.995
2 4.990005
3 4.985015
```

Contoh ini hanya memperlihatkan pengecilannya. Pada training sungguhan, langkah dari gradien ditambahkan juga.

Huruf **W** berarti *weight decay*. Pada Adam biasa, *weight decay* yang dicampur ke gradien ikut diubah oleh penyesuaian
langkah. AdamW memisahkannya, sehingga pengaruhnya lebih konsisten.

## Memakainya

Dengan loop manual:

```python
import torch

optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
```

Dengan `Trainer`, AdamW sudah menjadi optimizer bawaan. Cukup isi `learning_rate` dan `weight_decay`:

```python
args = TrainingArguments(output_dir="hasil", learning_rate=2e-5, weight_decay=0.01)
```

Nilai `0.01` adalah titik awal yang umum. Biasanya *learning rate* dan jumlah epoch lebih berpengaruh, jadi atur keduanya
lebih dulu.

## Ringkasan

- Adam menyesuaikan langkah untuk tiap parameter.
- *Weight decay* menahan bobot agar tidak terlalu besar.
- AdamW memisahkan keduanya dan menjadi bawaan `Trainer`.
