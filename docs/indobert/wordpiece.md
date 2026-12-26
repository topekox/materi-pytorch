# WordPiece

## Learning objectives

- Memahami cara WordPiece memecah kata.
- Membaca tanda `##`.
- Menulis versi sederhananya dengan Python.

## Gagasannya

WordPiece bekerja seperti menyusun kata dari kepingan yang tersedia. Aturannya:

1. Mulai dari kiri, cari **kepingan terpanjang** yang ada di vocabulary.
2. Ambil kepingan itu, lalu ulangi untuk sisa katanya.
3. Kepingan yang bukan di awal kata diberi tanda `##`.
4. Jika sisa kata tidak cocok dengan kepingan mana pun, **seluruh kata** menjadi `[UNK]`.

Tanda `##` membedakan posisi. `kan` berarti awal kata, sedangkan `##kan` berarti sambungan.

## Membuat versi sederhana

Vocabulary berikut buatan sendiri dan sangat kecil, hanya untuk belajar.

```python
vocab = {"[UNK]", "makan", "mem", "enak", "##baca", "##kan", "##an", "##nya"}

def wordpiece(kata):
    hasil, awal = [], 0
    while awal < len(kata):
        akhir = len(kata)
        while akhir > awal:
            potongan = kata[awal:akhir]
            if awal > 0:
                potongan = "##" + potongan
            if potongan in vocab:
                break
            akhir -= 1
        if akhir == awal:          # tidak ada kepingan yang cocok
            return ["[UNK]"]
        hasil.append(potongan)
        awal = akhir
    return hasil

for kata in ["makan", "makanannya", "membacakannya", "kopi"]:
    print(kata, "->", wordpiece(kata))
```

```text title="Output"
makan -> ['makan']
makanannya -> ['makan', '##an', '##nya']
membacakannya -> ['mem', '##baca', '##kan', '##nya']
kopi -> ['[UNK]']
```

Perhatikan "makanannya". Kata itu tidak ada di vocabulary, tetapi tetap bisa ditulis dari tiga kepingan. "kopi" menjadi
`[UNK]` karena vocabulary mainan ini tidak punya kepingan yang cocok.

## Langkah demi langkah

Untuk "makanannya":

| Langkah | Sisa kata | Kepingan terpanjang yang cocok |
| --- | --- | --- |
| 1 | `makanannya` | `makan` |
| 2 | `annya` | `##an` |
| 3 | `nya` | `##nya` |

## Dari mana vocabulary yang asli?

Vocabulary disusun dari korpus pre-training. Potongan yang sering dan berguna dimasukkan ke daftar, sampai jumlahnya
mencapai ukuran yang ditentukan. Vocabulary asli berisi puluhan ribu token, termasuk huruf tunggal, sehingga `[UNK]`
jarang muncul untuk teks biasa.

!!! warning "Jangan menukar tokenizer"
    ID 100 pada satu model bisa berarti token yang berbeda pada model lain. Tokenizer dan model harus selalu berasal
    dari nama yang sama.

## Kesalahpahaman umum

- **"WordPiece memahami imbuhan."** Tidak. Ia hanya mencocokkan potongan. Kadang hasilnya kebetulan sama dengan
  imbuhan, kadang tidak.
- **"Satu kata sama dengan satu token."** Tidak selalu. Kalimat 10 kata bisa menjadi 15 token.

## Latihan

Tambahkan `"kopi"` ke `vocab`, lalu jalankan `wordpiece("kopinya")`. Apa hasilnya?

??? success "Jawaban"
    `['kopi', '##nya']`.

## Ringkasan

- WordPiece mengambil kepingan terpanjang dari kiri ke kanan.
- `##` berarti potongan sambungan.
- Tokenizer harus sepasang dengan modelnya.
