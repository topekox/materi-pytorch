# Feed-Forward dan GELU

## Learning objectives

- Memahami tugas *feed-forward* setelah *attention*.
- Mengenal GELU dan bedanya dengan ReLU.
- Menghitung porsi parameternya.

## Setelah bertukar informasi, diolah

*Attention* hanya **mencampur** value dengan bobot tertentu. Untuk mengolah campuran itu, setiap encoder memiliki
*feed-forward network* (FFN), yaitu dua layer linear dengan aktivasi di antaranya:

$$
\text{FFN}(x) = W_2 \cdot \text{GELU}(W_1 x + b_1) + b_2
$$

```mermaid
flowchart LR
    A["768"] -->|"Linear"| B["3.072"] -->|"GELU"| C["3.072"] -->|"Linear"| D["768"]
```

Vektor dilebarkan empat kali, diberi aktivasi, lalu dikembalikan ke ukuran semula. Ruang yang lebih lebar memberi model
lebih banyak pola untuk dikenali sebelum dirangkum kembali.

## Bekerja per token

FFN diterapkan pada tiap token **secara terpisah**, dengan bobot yang sama. Token "ular" tidak melihat "bisa" di tahap ini.

| | Attention | Feed-forward |
| --- | --- | --- |
| Antar-token | saling melihat | tidak saling melihat |
| Peran | mengumpulkan informasi | mengolah informasi |
| Kebutuhan hitung terhadap panjang teks | kuadratik | linear |

`nn.Linear` di PyTorch sudah bekerja seperti ini, karena hanya dimensi terakhir yang diubah:

```python
import torch
from torch import nn

ffn = nn.Sequential(nn.Linear(768, 3072), nn.GELU(), nn.Linear(3072, 768))
x = torch.rand(2, 5, 768)

semua = ffn(x)
satu = ffn(x[:, 3])              # hanya token ke-4
print(semua.shape)
print(torch.allclose(semua[:, 3], satu, atol=1e-5))
```

```text title="Output"
torch.Size([2, 5, 768])
True
```

Hasil token ke-4 sama, baik diolah bersama token lain maupun sendirian.

## GELU

Tanpa aktivasi, dua layer linear hanya setara dengan satu layer linear. Alasannya ada di
[Non-Linearitas](../pytorch-classification/non-linearitas.md). BERT memakai **GELU**, mengikuti GPT, bukan ReLU.

$$
\text{GELU}(x) = x \cdot \Phi(x)
$$

$\Phi(x)$ adalah peluang sebuah angka dari distribusi normal baku bernilai di bawah $x$. Jadi, $x$ dikalikan dengan "seberapa
besar nilainya dibandingkan nilai pada umumnya".

```python
from math import erf, sqrt

def gelu(x):
    return x * 0.5 * (1 + erf(x / sqrt(2)))

def relu(x):
    return max(0.0, x)

print("    x    ReLU    GELU")
for x in [-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0]:
    print(f"{x:5.1f} {relu(x):7.3f} {gelu(x):7.3f}")
```

```text title="Output"
    x    ReLU    GELU
 -3.0   0.000  -0.004
 -1.0   0.000  -0.159
 -0.5   0.000  -0.154
  0.0   0.000   0.000
  0.5   0.500   0.346
  1.0   1.000   0.841
  3.0   3.000   2.996
```

| | ReLU | GELU |
| --- | --- | --- |
| Nilai negatif | selalu 0 | negatif kecil, mendekati 0 jika sangat negatif |
| Di sekitar 0 | patah | melengkung halus |
| Gradien untuk nilai agak negatif | 0 | tidak nol |

Karena gradiennya tidak langsung nol, unit yang sedikit negatif masih bisa diperbaiki.

## Bagian terbesar encoder

```python
H, F = 768, 3072
attention = 4 * (H * H + H)
ffn = (H * F + F) + (F * H + H)

print("Attention   :", attention)
print("Feed-forward:", ffn)
print("Porsi FFN   :", round(ffn / (ffn + attention) * 100, 1), "%")
```

```text title="Output"
Attention   : 2362368
Feed-forward: 4722432
Porsi FFN   : 66.7 %
```

Walaupun *attention* lebih terkenal, sekitar dua pertiga parameter encoder ada di *feed-forward*.

## Latihan

Apa yang terjadi jika semua *feed-forward* dihapus dari BERT?

??? success "Jawaban"
    Setiap encoder hanya mencampur vektor token dengan rata-rata berbobot. Softmax memang non-linear, tetapi isi vektornya
    sendiri hanya melewati perkalian linear dan LayerNorm, sehingga kemampuan mengolah informasi jauh berkurang.

## Ringkasan

- FFN mengolah tiap token sendiri-sendiri: 768 menjadi 3.072, lalu kembali ke 768.
- GELU mirip ReLU, tetapi halus dan tidak mematikan nilai negatif sepenuhnya.
- Sekitar dua pertiga parameter encoder ada di FFN.
