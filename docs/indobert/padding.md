# Padding

## Learning objectives

- Memahami mengapa panjang kalimat dalam satu batch harus sama.
- Membuat *padding* secara manual.
- Membedakan *padding* tetap dan dinamis.

## Masalah: panjang kalimat berbeda

Model memproses beberapa kalimat sekaligus dalam satu **batch**. Batch disimpan sebagai tensor, dan tensor harus
berbentuk kotak: setiap baris sama panjang. Padahal kalimat hampir selalu berbeda panjang.

Pada gambar, masalah ini diselesaikan dengan *resize*. Pada teks, kita **menambahkan isian** di akhir kalimat pendek.

## Membuat padding sendiri

```python
PAD = 0
batch = [
    [2, 11, 12, 13, 3],
    [2, 14, 3],
]

panjang = max(len(k) for k in batch)
hasil = [k + [PAD] * (panjang - len(k)) for k in batch]

for baris in hasil:
    print(baris)
```

```text title="Output"
[2, 11, 12, 13, 3]
[2, 14, 3, 0, 0]
```

Sekarang bentuknya 2 × 5 dan bisa dijadikan tensor. Angka 0 di sini hanya contoh ID untuk token `[PAD]`. Pada kode
sungguhan, ambil dari `tokenizer.pad_token_id`.

## Tetap atau dinamis?

| Cara | Panjang akhir | Akibat |
| --- | --- | --- |
| **Tetap** (`padding="max_length"`) | selalu sama, misalnya 128 | mudah, tetapi banyak isian sia-sia |
| **Dinamis** (`padding=True`) | kalimat terpanjang di batch itu | lebih cepat dan hemat memori |

Contoh: satu batch berisi 4 kalimat dengan panjang 8, 10, 6, dan 12 token.

```python
panjang = [8, 10, 6, 12]
print("Tetap 128:", 128 * len(panjang), "token")
print("Dinamis  :", max(panjang) * len(panjang), "token")
```

```text title="Output"
Tetap 128: 512 token
Dinamis  : 48 token
```

Isi aslinya sama, tetapi *padding* tetap membuat model memproses lebih dari sepuluh kali lipat token. Karena itu kita akan
memakai *padding* dinamis lewat `DataCollatorWithPadding`.

## Ringkasan

- *Padding* menambahkan `[PAD]` agar panjang kalimat dalam batch sama.
- *Padding* dinamis lebih hemat daripada panjang tetap.
- Isian tidak bermakna, jadi model perlu diberi tahu untuk mengabaikannya. Caranya ada di sub-bab berikutnya.
