# Menghitung Attention

## Learning objectives

- Menghitung *self-attention* lengkap untuk tiga token.
- Membaca tabel bobot perhatian.
- Mencocokkannya dengan satu baris kode PyTorch.

## Rumusnya

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right) V
$$

Rumus ini adalah empat langkah pendek. Kita pakai Q, K, dan V dari halaman sebelumnya:

| Token | q | k | v |
| --- | --- | --- | --- |
| ular | [1, 0] | [2, 0] | [1, 2] |
| punya | [1, 1] | [0, 1] | [3, 0] |
| bisa | [2, 1] | [2, 1] | [4, 2] |

## Langkah 1: skor

Kalikan query setiap token dengan key setiap token (*dot product*). Makin besar hasilnya, makin cocok.

Untuk "bisa" dengan $q = [2, 1]$:

- terhadap "ular": $2 \cdot 2 + 1 \cdot 0 = 4$
- terhadap "punya": $2 \cdot 0 + 1 \cdot 1 = 1$
- terhadap "bisa": $2 \cdot 2 + 1 \cdot 1 = 5$

## Langkah 2 sampai 4

- **Langkah 2**: bagi skor dengan $\sqrt{d_k}$. Di sini $d_k = 2$, yaitu panjang vektor key.
- **Langkah 3**: softmax pada tiap baris, sehingga bobotnya berjumlah 1.
- **Langkah 4**: jumlahkan semua value sesuai bobotnya.

```python
from math import exp, sqrt

def kali(X, W):
    return [[sum(x * w for x, w in zip(baris, kolom)) for kolom in zip(*W)]
            for baris in X]

def softmax(baris):
    e = [exp(s) for s in baris]
    return [x / sum(e) for x in e]

token = ["ular", "punya", "bisa"]
Q = [[1, 0], [1, 1], [2, 1]]
K = [[2, 0], [0, 1], [2, 1]]
V = [[1, 2], [3, 0], [4, 2]]
d_k = 2

K_transpos = list(zip(*K))
skor = kali(Q, K_transpos)                                     # langkah 1
skala = [[s / sqrt(d_k) for s in baris] for baris in skor]     # langkah 2
bobot = [softmax(baris) for baris in skala]                    # langkah 3
hasil = kali(bobot, V)                                         # langkah 4

for t, s, b, h in zip(token, skor, bobot, hasil):
    print(f"{t:6} skor={s} bobot={[round(x, 2) for x in b]} hasil={[round(x, 2) for x in h]}")
```

```text title="Output"
ular   skor=[2, 0, 2] bobot=[0.45, 0.11, 0.45] hasil=[2.55, 1.78]
punya  skor=[2, 1, 3] bobot=[0.28, 0.14, 0.58] hasil=[3.01, 1.72]
bisa   skor=[4, 1, 5] bobot=[0.32, 0.04, 0.64] hasil=[3.01, 1.92]
```

![Matriks skor, bobot perhatian, dan vektor baru untuk tiga token](../assets/images/bert-hitung-attention.svg)

Jumlah bobot yang tampak bisa meleset sedikit dari 1 karena pembulatan dua desimal.

## Membaca hasilnya

Lihat baris "bisa": 32% dari "ular", 4% dari "punya", dan 64% dari dirinya sendiri. Vektor barunya:

$$
0{,}32 \cdot [1, 2] + 0{,}04 \cdot [3, 0] + 0{,}64 \cdot [4, 2] \approx [3{,}01,\ 1{,}92]
$$

Vektor "bisa" sekarang memuat informasi dari "ular". Jika kalimatnya "dia bisa berenang", campurannya berbeda, sehingga
vektornya pun berbeda. Inilah asal **vektor kontekstual**.

!!! note "Kebetulan yang menarik"
    Angka pertama untuk "punya" dan "bisa" sama-sama 3,01 setelah dibulatkan, padahal bobotnya berbeda. Yang mewakili sebuah
    token adalah seluruh vektornya, bukan satu angka.

## Versi PyTorch

Semua langkah tadi muat dalam satu fungsi:

```python
import torch

def attention(Q, K, V):
    d_k = K.shape[-1]
    skor = Q @ K.transpose(-2, -1) / d_k ** 0.5
    bobot = skor.softmax(dim=-1)
    return bobot @ V, bobot

Q = torch.tensor([[1., 0.], [1., 1.], [2., 1.]])
K = torch.tensor([[2., 0.], [0., 1.], [2., 1.]])
V = torch.tensor([[1., 2.], [3., 0.], [4., 2.]])

hasil, bobot = attention(Q, K, V)
print(hasil.shape, bobot.shape)
```

```text title="Output"
torch.Size([3, 2]) torch.Size([3, 3])
```

`dim=-1` penting: softmax berjalan sepanjang **kolom** dalam satu baris, yaitu pada semua token yang diperhatikan. Jika
salah menjadi `dim=-2`, yang berjumlah 1 adalah kolomnya, dan artinya berubah. PyTorch juga menyediakan versi cepatnya,
`torch.nn.functional.scaled_dot_product_attention`.

## Ukuran matriks bobot

Setiap token memperhatikan semua token, sehingga matriks bobot berukuran `[L, L]`. Panjang teks dua kali lipat berarti
matriksnya **empat kali** lipat:

| Panjang teks | Isi matriks bobot per head |
| --- | --- |
| 128 | 16.384 |
| 256 | 65.536 |
| 512 | 262.144 |

Inilah alasan teks panjang cepat menghabiskan memori GPU.

## Latihan

Misalkan semua skor pada satu baris bernilai sama. Apa yang terjadi pada bobot dan vektor hasilnya?

??? success "Jawaban"
    Bobotnya terbagi rata, yaitu 1/L untuk tiap token, sehingga vektor hasilnya adalah rata-rata biasa dari semua value.

## Ringkasan

- *Attention* adalah skor, skala, softmax, lalu campur value.
- Baris matriks bobot menunjukkan dari mana sebuah token mengambil informasi.
- Kebutuhan memorinya tumbuh kuadratik terhadap panjang teks.
