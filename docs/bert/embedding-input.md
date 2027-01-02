# Embedding Input

## Learning objectives

- Memahami tiga embedding yang dijumlahkan BERT.
- Menjelaskan mengapa informasi posisi harus ditambahkan.
- Menghitung ukuran ketiga tabelnya.

## Dari nomor ke vektor

ID token hanya nomor urut. ID 2.000 tidak berarti "dua kali" ID 1.000. Karena itu setiap ID dipakai untuk **mengambil satu
baris** dari sebuah tabel. Baris itu berisi 768 angka yang dipelajari selama training.

BERT memakai tiga tabel sekaligus, lalu menjumlahkan hasilnya:

$$
\text{input}_i = E_{\text{token}}(t_i) + E_{\text{segmen}}(s_i) + E_{\text{posisi}}(i)
$$

![Token, segmen, dan posisi masing-masing menjadi vektor lalu dijumlahkan](../assets/images/bert-embedding-input.svg)

| Embedding | Jumlah baris | Informasi |
| --- | --- | --- |
| Token | 30.522 | kata atau kepingan apa |
| Segmen | 2 | kalimat A atau B |
| Posisi | 512 | urutan ke berapa |

## Mengapa posisi perlu ditambahkan?

*Self-attention* memandang kalimat sebagai **kumpulan** token, bukan urutan. Tanpa posisi, dua kalimat ini tidak bisa
dibedakan:

- "anjing mengejar kucing"
- "kucing mengejar anjing"

Kita bisa membuktikannya dengan tabel kecil. Di sini tiap vektor berisi 2 angka.

```python
E_token = {"anjing": [1, 0], "mengejar": [0, 1], "kucing": [2, 2]}
E_posisi = [[10, 0], [0, 10], [10, 10]]

def embed(kalimat, pakai_posisi):
    hasil = []
    for i, kata in enumerate(kalimat.split()):
        v = E_token[kata]
        if pakai_posisi:
            v = [a + b for a, b in zip(v, E_posisi[i])]
        hasil.append(v)
    return hasil

a, b = "anjing mengejar kucing", "kucing mengejar anjing"
for pakai in (False, True):
    sama = sorted(embed(a, pakai)) == sorted(embed(b, pakai))
    print("Pakai posisi:", pakai, "| kumpulan vektornya sama:", sama)
```

```text title="Output"
Pakai posisi: False | kumpulan vektornya sama: True
Pakai posisi: True | kumpulan vektornya sama: False
```

`sorted` dipakai untuk mengabaikan urutan, seperti yang dilakukan *attention*. Tanpa posisi, kedua kalimat identik. Dengan
posisi, "anjing" di awal berbeda dari "anjing" di akhir.

## Mengapa dijumlahkan, bukan digabung?

Jika digabung berdampingan, vektornya menjadi 3 × 768 = 2.304 angka, dan semua lapisan sesudahnya ikut membesar.
Penjumlahan menjaga ukurannya tetap 768. Informasinya tidak langsung hilang, karena dalam ruang berdimensi besar model dapat
belajar menaruh informasi kata dan posisi pada arah yang berbeda.

## Posisi dipelajari, bukan rumus

Transformer asli memakai pola sinus dan kosinus untuk posisi. BERT memakai **tabel yang dipelajari**, seperti tabel token.

Akibatnya ada batas keras: tabelnya hanya punya 512 baris. Posisi ke-513 tidak punya vektor, sehingga teks yang lebih
panjang akan menimbulkan error. Batas ini tidak bisa dilewati hanya dengan mengubah `max_length`.

## Setelah dijumlahkan

Hasil penjumlahan dilewatkan ke **LayerNorm**, lalu **dropout** 0,1:

```mermaid
flowchart LR
    A["Token"] --> S(("+"))
    B["Segmen"] --> S
    C["Posisi"] --> S
    S --> L["LayerNorm"] --> D["Dropout 0,1"] --> E["Encoder 1"]
```

## Berapa parameternya?

```python
V, L, S, H = 30522, 512, 2, 768

print("Token  :", V * H)
print("Posisi :", L * H)
print("Segmen :", S * H)
print("Norm   :", 2 * H)
print("Total  :", (V + L + S + 2) * H)
```

```text title="Output"
Token  : 23440896
Posisi : 393216
Segmen : 1536
Norm   : 1536
Total  : 23837184
```

Hampir semuanya ada di tabel token. Ini sebabnya model dengan vocabulary besar, misalnya model banyak bahasa, memiliki jauh
lebih banyak parameter walaupun jumlah encodernya sama.

## Latihan

Pada pasangan kalimat, token `[SEP]` muncul dua kali. Apakah vektor input keduanya sama?

??? success "Jawaban"
    Tidak. Embedding tokennya sama, tetapi posisinya berbeda. Segmennya juga berbeda: `[SEP]` pertama milik segmen A, dan
    yang kedua milik segmen B.

## Ringkasan

- Input encoder adalah jumlah embedding token, segmen, dan posisi.
- Tanpa posisi, urutan kata tidak terlihat oleh *attention*.
- Tabel posisi hanya 512 baris, dan dari sinilah batas panjang BERT berasal.
