# Teks Menjadi Angka

## Learning objectives

- Memahami mengapa teks harus diubah menjadi angka.
- Mengenal token, vocabulary, dan ID.
- Mengetahui kelemahan memecah teks per kata atau per huruf.

## Mengapa harus angka?

Model hanya bisa menghitung. Ia dapat mengalikan dan menjumlahkan angka, tetapi tidak dapat mengalikan kata "enak".
Jadi, langkah pertama selalu mengubah teks menjadi angka.

Bayangkan sebuah kamus bernomor. Setiap kata punya nomor, dan kalimat ditulis ulang sebagai deretan nomor itu.

## Tiga langkah

1. **Tokenisasi**: pecah kalimat menjadi potongan (token).
2. **Vocabulary**: siapkan daftar token beserta nomornya.
3. **Encoding**: ganti tiap token dengan nomornya (ID).

```python
kalimat = "makanannya enak dan murah"

token = kalimat.split()
vocab = {"[UNK]": 0, "makanannya": 1, "enak": 2, "dan": 3, "murah": 4}
ids = [vocab.get(t, vocab["[UNK]"]) for t in token]

print(token)
print(ids)
```

```text title="Output"
['makanannya', 'enak', 'dan', 'murah']
[1, 2, 3, 4]
```

## Kata yang tidak ada di daftar

Bagaimana jika muncul kata baru?

```python
kalimat_baru = "makanan itu enak"
print([vocab.get(t, vocab["[UNK]"]) for t in kalimat_baru.split()])
```

```text title="Output"
[0, 0, 2]
```

"makanan" dan "itu" sama-sama menjadi 0, yaitu `[UNK]` (*unknown*, tidak dikenal). Padahal "makanan" mirip sekali
dengan "makanannya" yang ada di daftar. Informasi itu hilang.

## Per kata, per huruf, atau di antaranya?

| Cara | Kelebihan | Kelemahan |
| --- | --- | --- |
| Per kata | tiap token bermakna | daftar sangat besar, kata baru menjadi `[UNK]` |
| Per huruf | daftar kecil, tidak ada kata asing | deretan sangat panjang, satu huruf hampir tidak bermakna |
| **Per potongan kata** (*subword*) | daftar sedang, kata baru bisa disusun dari potongan | pemecahannya kadang tidak sesuai tata bahasa |

Bahasa Indonesia kaya imbuhan: *makan, makanan, makanannya, dimakan, memakan*. Subword cocok karena bagian seperti
"makan" bisa dipakai bersama. BERT memakai cara ketiga, dengan metode bernama **WordPiece**.

## Latihan

Ubah "enak dan enak" menjadi ID dengan vocabulary di atas.

??? success "Jawaban"
    `[2, 3, 2]`. Kata yang sama selalu mendapat ID yang sama.

## Ringkasan

- Teks dipecah menjadi token, lalu tiap token diganti ID.
- Token yang tidak dikenal menjadi `[UNK]`.
- Subword adalah jalan tengah antara kata dan huruf.
