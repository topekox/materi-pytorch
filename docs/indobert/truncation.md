# Truncation

## Learning objectives

- Memahami batas panjang input BERT.
- Memilih `max_length` berdasarkan data.
- Mengetahui pilihan untuk teks panjang.

## BERT punya batas

Model BERT yang kita pakai menerima paling banyak **512 token** sekali baca, termasuk `[CLS]` dan `[SEP]`. Batas ini
berasal dari banyaknya posisi yang dipelajari saat pre-training. Teks yang lebih panjang harus dipotong, dan pemotongan
ini disebut **truncation**.

```python
MAKS = 6
CLS, SEP = 2, 3
isi = [11, 12, 13, 14, 15, 16, 17]

potong = [CLS] + isi[:MAKS - 2] + [SEP]
print(potong)
print("Panjang:", len(potong))
```

```text title="Output"
[2, 11, 12, 13, 14, 3]
Panjang: 6
```

Dua tempat disisihkan untuk token khusus. Token 15, 16, dan 17 **hilang** dan tidak pernah dilihat model.

## Memilih max_length

Makin panjang, makin lambat dan makin boros memori. Pilih berdasarkan datamu, bukan tebakan. Cara sederhananya: cari
panjang yang mencakup sekitar 95% data.

```python
panjang = sorted([12, 15, 18, 20, 22, 25, 28, 30, 34, 120])

for maks in [32, 64, 128]:
    utuh = sum(p <= maks for p in panjang)
    print(f"max_length={maks}: {utuh} dari {len(panjang)} utuh")
```

```text title="Output"
max_length=32: 8 dari 10 utuh
max_length=64: 9 dari 10 utuh
max_length=128: 10 dari 10 utuh
```

Pada contoh ini 64 sudah cukup jika satu teks yang terpotong bisa diterima.

## Jika teksnya memang panjang

| Pilihan | Kapan dipakai |
| --- | --- |
| Ambil bagian awal | informasi penting ada di depan, misalnya berita |
| Ambil bagian awal dan akhir | kesimpulan sering ada di akhir, misalnya ulasan panjang |
| Pecah menjadi beberapa bagian, lalu gabungkan hasilnya | seluruh isi penting |

Mulailah dari yang pertama. Cara lain baru dicoba jika terbukti banyak kesalahan berasal dari teks yang terpotong.

## Ketiganya bersama

| Istilah | Untuk kalimat | Yang dilakukan |
| --- | --- | --- |
| *Truncation* | terlalu panjang | memotong |
| *Padding* | terlalu pendek | menambah `[PAD]` |
| *Attention mask* | semua | menandai mana yang asli |

## Latihan

Dengan `max_length=128`, berapa token isi paling banyak yang bisa masuk untuk satu kalimat?

??? success "Jawaban"
    126, karena dua tempat dipakai `[CLS]` dan `[SEP]`.

## Ringkasan

- BERT di bab ini menerima paling banyak 512 token.
- Pilih `max_length` dari sebaran panjang data.
- Bagian yang dipotong tidak pernah dilihat model.
