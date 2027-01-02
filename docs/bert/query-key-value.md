# Query, Key, dan Value

## Learning objectives

- Memahami peran query, key, dan value.
- Mengetahui dari mana ketiganya berasal.
- Menjelaskan mengapa satu vektor saja tidak cukup.

## Tujuannya

Pada "ular punya bisa", kata "bisa" perlu informasi dari "ular" agar artinya jelas. *Self-attention* melakukannya dengan
membuat **vektor baru** untuk "bisa", yaitu campuran dari vektor semua kata, dengan porsi yang berbeda-beda.

Jadi ada dua pertanyaan: **berapa porsinya**, dan **apa yang dicampur**?

## Analogi perpustakaan

Kamu datang ke perpustakaan dengan kebutuhan tertentu:

| Perpustakaan | Attention | Peran |
| --- | --- | --- |
| Kebutuhan yang kamu sebutkan | **Query** | apa yang saya cari |
| Judul di punggung buku | **Key** | apa yang saya tawarkan |
| Isi buku | **Value** | informasi yang saya berikan |

Kamu mencocokkan kebutuhan dengan **judul**, tetapi yang kamu bawa pulang adalah **isinya**. Bedanya, *attention* tidak
memilih satu buku. Ia mengambil sedikit dari semua buku, dan paling banyak dari yang paling cocok.

## Dari mana asalnya?

Setiap token punya satu vektor $x$. Tiga matriks yang dipelajari mengubahnya menjadi tiga vektor:

$$
q = x W_Q \qquad k = x W_K \qquad v = x W_V
$$

```python
def kali(X, W):
    """Perkalian matriks dengan Python biasa."""
    return [[sum(x * w for x, w in zip(baris, kolom)) for kolom in zip(*W)]
            for baris in X]

token = ["ular", "punya", "bisa"]
X = [[1, 0],     # ular
     [0, 1],     # punya
     [1, 1]]     # bisa

W_Q = [[1, 0], [1, 1]]
W_K = [[2, 0], [0, 1]]
W_V = [[1, 2], [3, 0]]

Q, K, V = kali(X, W_Q), kali(X, W_K), kali(X, W_V)
for i, t in enumerate(token):
    print(f"{t:6} q={Q[i]} k={K[i]} v={V[i]}")
```

```text title="Output"
ular   q=[1, 0] k=[2, 0] v=[1, 2]
punya  q=[1, 1] k=[0, 1] v=[3, 0]
bisa   q=[2, 1] k=[2, 1] v=[4, 2]
```

Angka di `W_Q`, `W_K`, dan `W_V` dipilih agar mudah dihitung. Pada BERT, isinya hasil training.

Periksa satu dengan tangan. Untuk "bisa", $x = [1, 1]$:

$$
q = [1 \cdot 1 + 1 \cdot 1,\ \ 1 \cdot 0 + 1 \cdot 1] = [2, 1]
$$

## Mengapa tidak memakai x saja?

Kita bisa saja mencocokkan $x$ dengan $x$. Ada dua masalah:

1. **Hubungannya selalu simetris.** Skor "ular" terhadap "bisa" pasti sama dengan "bisa" terhadap "ular". Padahal, "bisa"
   mungkin sangat membutuhkan "ular", sedangkan "ular" tidak terlalu membutuhkan "bisa".
2. **Tidak ada yang dipelajari.** Kecocokan hanya berarti "vektornya mirip". Padahal kata kerja perlu mencari pelaku, bukan
   kata kerja lain yang mirip.

Dengan $W_Q$ dan $W_K$ yang terpisah, model bebas mempelajari "kata seperti saya perlu mencari kata seperti apa".

```python
def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

print("Dengan x  :", dot(X[1], X[2]), dot(X[2], X[1]))
print("Dengan q,k:", dot(Q[1], K[2]), dot(Q[2], K[1]))
```

```text title="Output"
Dengan x  : 1 1
Dengan q,k: 3 1
```

Baris pertama: "punya" ke "bisa" sama dengan "bisa" ke "punya". Baris kedua: keduanya kini boleh berbeda.

## Disebut self karena...

Query, key, dan value semuanya berasal dari **kalimat yang sama**. Pada penerjemahan, decoder juga memakai
*cross-attention*: query dari kalimat yang sedang ditulis, sedangkan key dan value dari kalimat asal. BERT hanya memakai
*self-attention*.

## Latihan

Hitung $k$ dan $v$ untuk token baru dengan $x = [2, 1]$.

??? success "Jawaban"
    $k = [2 \cdot 2 + 1 \cdot 0,\ 2 \cdot 0 + 1 \cdot 1] = [4, 1]$ dan
    $v = [2 \cdot 1 + 1 \cdot 3,\ 2 \cdot 2 + 1 \cdot 0] = [5, 4]$.

## Ringkasan

- Query mencari, key ditawarkan, value diberikan.
- Ketiganya adalah hasil perkalian vektor token dengan tiga matriks yang dipelajari.
- Query dan key yang terpisah membuat hubungan antar-kata boleh tidak simetris.
