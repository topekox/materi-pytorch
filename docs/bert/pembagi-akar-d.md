# Pembagi Akar d

## Learning objectives

- Memahami mengapa skor dibagi $\sqrt{d_k}$.
- Melihat akibat skor yang terlalu besar pada softmax.
- Membuktikan bahwa besar skor tumbuh mengikuti dimensi.

## Masalah: dot product membesar

*Dot product* menjumlahkan $d_k$ perkalian. Makin panjang vektornya, makin banyak yang dijumlahkan, sehingga nilainya makin
menyebar jauh dari nol.

Paper Transformer merumuskannya begini: jika setiap komponen $q$ dan $k$ saling bebas, rata-ratanya 0, dan variansinya 1,
maka *dot product*-nya memiliki rata-rata 0 dan variansi $d_k$.

Kita bisa memeriksanya tanpa angka acak. Ambil vektor yang isinya hanya +1 atau -1 (rata-rata 0, variansi 1), lalu coba
**semua** kemungkinan:

```python
from itertools import product

def variansi(angka):
    rata = sum(angka) / len(angka)
    return sum((a - rata) ** 2 for a in angka) / len(angka)

for d in [1, 2, 4, 6]:
    vektor = list(product([-1, 1], repeat=d))
    semua = [sum(x * y for x, y in zip(q, k)) for q in vektor for k in vektor]
    print(f"d={d}  variansi={variansi(semua)}  setelah dibagi akar d={variansi([s / d ** 0.5 for s in semua]):.2f}")
```

```text title="Output"
d=1  variansi=1.0  setelah dibagi akar d=1.00
d=2  variansi=2.0  setelah dibagi akar d=1.00
d=4  variansi=4.0  setelah dibagi akar d=1.00
d=6  variansi=6.0  setelah dibagi akar d=1.00
```

Variansinya persis sama dengan $d$. Setelah dibagi $\sqrt{d}$, variansinya kembali menjadi 1, berapa pun dimensinya. Pada
BERT, tiap head memakai $d_k = 64$, sehingga pembaginya $\sqrt{64} = 8$.

## Mengapa skor besar merugikan?

Softmax bekerja dengan eksponensial, sehingga selisih kecil pun diperbesar. Bandingkan skor yang sama dalam dua skala:

```python
from math import exp

def softmax(skor):
    e = [exp(s) for s in skor]
    return [x / sum(e) for x in e]

skor = [8.0, 16.0, 4.0]
for nama, s in [("tanpa pembagi", skor), ("dibagi 8", [x / 8 for x in skor])]:
    p = softmax(s)
    gradien = [x * (1 - x) for x in p]
    print(nama)
    print("  bobot  :", [round(x, 4) for x in p])
    print("  gradien:", [round(x, 4) for x in gradien])
```

```text title="Output"
tanpa pembagi
  bobot  : [0.0003, 0.9997, 0.0]
  gradien: [0.0003, 0.0003, 0.0]
dibagi 8
  bobot  : [0.2312, 0.6285, 0.1402]
  gradien: [0.1778, 0.2335, 0.1206]
```

Tanpa pembagi, satu token mengambil hampir seluruh bobot. Akibatnya ada dua:

1. **Campurannya hilang.** *Attention* berubah menjadi "pilih satu", padahal kita ingin menggabungkan beberapa sumber.
2. **Gradiennya hampir nol.** Turunan bobot terhadap skornya sendiri adalah $p(1 - p)$. Jika $p$ mendekati 0 atau 1, hasilnya
   mendekati 0, sehingga bobot model hampir tidak bisa diperbaiki.

Dengan pembagi, bobotnya lebih merata dan gradiennya cukup besar untuk belajar.

!!! note "Bukan berarti bobot tajam dilarang"
    Setelah dilatih, sebuah head boleh saja sangat terfokus pada satu token. Pembagi ini menjaga agar model tidak **memulai**
    dari keadaan yang sudah jenuh.

## Mengapa akar, bukan d?

Variansi dihitung dari kuadrat. Membagi angka dengan $c$ membuat variansinya terbagi $c^2$. Agar variansi $d_k$ menjadi 1,
pembaginya harus $\sqrt{d_k}$. Jika dibagi $d_k$, skornya terlalu kecil dan semua bobot hampir sama rata.

## Latihan

Sebuah model memakai vektor 1024 dengan 16 head. Berapa pembagi skornya?

??? success "Jawaban"
    $d_k = 1024 / 16 = 64$, sehingga pembaginya 8. Sama dengan BERT base, walaupun vektornya lebih besar.

## Ringkasan

- Variansi *dot product* tumbuh sebesar $d_k$.
- Skor yang terlalu besar membuat softmax jenuh dan gradien mengecil.
- Pembagi $\sqrt{d_k}$ mengembalikan variansinya ke sekitar 1.
