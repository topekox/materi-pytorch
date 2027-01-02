# Mask di Attention

## Learning objectives

- Mengetahui letak *attention mask* di dalam perhitungan.
- Membentuk mask agar cocok dengan skor `[B, head, L, L]`.
- Membedakan mask BERT dengan mask pada GPT.

## Di mana mask bekerja?

Fungsi *attention mask* dari sisi pengguna ada di [Attention Mask](../indobert/attention-mask.md): angka 1 untuk token asli
dan 0 untuk isian. Di sini kita melihat cara kerjanya di dalam model.

Mask dipasang **setelah skor dihitung, sebelum softmax**:

```mermaid
flowchart LR
    A["Skor<br/>QK / akar d"] --> B["Isi kolom [PAD]<br/>dengan -∞"] --> C["Softmax"] --> D["Kolom [PAD]<br/>berbobot 0"]
```

Mengapa minus tak hingga? Karena $e^{-\infty} = 0$. Bobotnya tepat nol dan sisanya tetap berjumlah 1.

```python
from math import exp, inf

def softmax(skor):
    e = [exp(s) for s in skor]
    return [x / sum(e) for x in e]

skor = [2.0, 1.0, 3.0]        # token ketiga adalah [PAD]
mask = [1, 1, 0]

benar = softmax([s if m else -inf for s, m in zip(skor, mask)])
salah = [p * m for p, m in zip(softmax(skor), mask)]

print("Sebelum softmax:", [round(x, 3) for x in benar], "jumlah", round(sum(benar), 3))
print("Sesudah softmax:", [round(x, 3) for x in salah], "jumlah", round(sum(salah), 3))
```

```text title="Output"
Sebelum softmax: [0.731, 0.269, 0.0] jumlah 1.0
Sesudah softmax: [0.245, 0.09, 0.0] jumlah 0.335
```

Mengalikan dengan 0 **sesudah** softmax tampak masuk akal, tetapi jumlah bobotnya tidak lagi 1. Porsi yang sudah diambil
`[PAD]` hilang begitu saja, sehingga vektornya mengecil.

## Menyesuaikan bentuk

Skor berbentuk `[B, head, L, L]`, sedangkan mask dari tokenizer berbentuk `[B, L]`. Kita tambahkan dua dimensi berukuran 1
agar *broadcasting* bekerja:

```python
import torch

attention_mask = torch.tensor([[1, 1, 1, 1],
                               [1, 1, 0, 0]])
skor = torch.zeros(2, 12, 4, 4)                 # [B, head, L, L]

mask = attention_mask[:, None, None, :]         # [B, 1, 1, L]
skor = skor.masked_fill(mask == 0, float("-inf"))
bobot = skor.softmax(dim=-1)

print(mask.shape)
print(bobot[1, 0])
```

```text title="Output"
torch.Size([2, 1, 1, 4])
tensor([[0.5000, 0.5000, 0.0000, 0.0000],
        [0.5000, 0.5000, 0.0000, 0.0000],
        [0.5000, 0.5000, 0.0000, 0.0000],
        [0.5000, 0.5000, 0.0000, 0.0000]])
```

Karena semua skornya 0, bobot terbagi rata pada token yang tersisa. Dua kolom terakhir, yaitu `[PAD]`, bernilai 0.

Perhatikan bahwa yang ditutup adalah **kolom** (token yang diperhatikan). Baris `[PAD]` tetap dihitung, tetapi hasilnya tidak
pernah dipakai: token lain tidak melihatnya, dan *loss* juga mengabaikannya.

!!! warning "Jika semua token ditutup"
    Jika satu baris seluruhnya $-\infty$, softmax menghasilkan `nan`. Ini terjadi pada kalimat yang mask-nya nol semua.
    Kalimat kosong pun sebaiknya tetap memiliki `[CLS]` dan `[SEP]`.

## Bedanya dengan GPT

GPT juga menutup **masa depan**, sehingga tiap token hanya melihat ke kiri. Ini disebut *causal mask*.

=== "BERT"

    | | ular | punya | bisa |
    | --- | --- | --- | --- |
    | **ular** | ya | ya | ya |
    | **punya** | ya | ya | ya |
    | **bisa** | ya | ya | ya |

=== "GPT"

    | | ular | punya | bisa |
    | --- | --- | --- | --- |
    | **ular** | ya | - | - |
    | **punya** | ya | ya | - |
    | **bisa** | ya | ya | ya |

Perbedaan "dua arah" dan "satu arah" ternyata hanya terletak pada mask ini, ditambah tugas pre-training yang menyesuaikannya.

## Latihan

Apa yang terjadi jika mask dibentuk menjadi `[B, 1, L, 1]`, bukan `[B, 1, 1, L]`?

??? success "Jawaban"
    Yang ditutup menjadi baris, bukan kolom. Token asli tetap memperhatikan `[PAD]`, dan baris `[PAD]` seluruhnya $-\infty$
    sehingga menghasilkan `nan`.

## Ringkasan

- Mask dipasang pada skor sebelum softmax, dengan nilai $-\infty$.
- Mask `[B, L]` diubah menjadi `[B, 1, 1, L]` agar menutup kolom `[PAD]`.
- BERT hanya menutup isian, sedangkan GPT juga menutup token di kanan.
