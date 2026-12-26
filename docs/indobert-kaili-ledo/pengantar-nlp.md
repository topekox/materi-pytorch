# Pengantar NLP

## Learning objectives

- Memahami apa itu *Natural Language Processing* (NLP).
- Mengenali jenis tugas NLP yang umum.
- Memahami mengapa teks harus diubah menjadi angka.

## Apa itu NLP?

**Natural Language Processing** adalah bidang yang membuat komputer mampu mengolah bahasa manusia, baik teks maupun
ucapan. Contohnya penyaring pesan sampah, mesin penerjemah, dan asisten percakapan.

Bahasa sulit bagi komputer karena:

- Satu kata bisa punya beberapa arti. Kata "bisa" dapat berarti *mampu* atau *racun ular*.
- Urutan kata mengubah makna. "Ani memanggil Budi" berbeda dengan "Budi memanggil Ani".
- Makna bergantung pada konteks, misalnya sindiran.

## Jenis tugas NLP

| Tugas | Input | Output | Contoh |
| --- | --- | --- | --- |
| Klasifikasi teks | satu teks | satu label | analisis sentimen, topik berita |
| Klasifikasi token | satu teks | label untuk tiap kata | NER (nama orang, tempat), POS tagging |
| Tanya jawab | pertanyaan dan paragraf | potongan jawaban | mencari jawaban dalam dokumen |
| Terjemahan | teks bahasa A | teks bahasa B | Indonesia ke Inggris |

Tiga tugas pertama cocok untuk BERT. Terjemahan memerlukan model yang membangkitkan teks, sehingga BERT saja kurang cocok.

Sepanjang bab ini, contoh yang dipakai adalah **analisis sentimen** dengan tiga label:

| Angka | Label | Contoh kalimat (bahasa Indonesia) |
| --- | --- | --- |
| 0 | negatif | "Pelayanannya lambat sekali." |
| 1 | netral | "Toko itu buka pukul delapan." |
| 2 | positif | "Makanannya enak dan segar." |

Jika tugas penelitianmu berbeda, alurnya tetap sama. Yang berubah adalah label dan bagian *classifier*.

## Teks harus menjadi angka

Sama seperti gambar pada computer vision, teks tidak bisa langsung masuk ke model. Alurnya:

```mermaid
flowchart LR
    A[Kalimat] --> B[Token] --> C[ID angka] --> D[Vektor] --> E[Model] --> F[Label]
```

Tiap tahap dibahas berurutan pada sub-bab berikutnya.

## Latihan

1. Tentukan jenis tugas untuk "mendeteksi nama desa dalam sebuah berita".
2. Cari satu kata bahasa Indonesia lain yang artinya bergantung pada konteks.

??? success "Jawaban nomor 1"
    Klasifikasi token (NER), karena tiap kata diberi label apakah termasuk nama tempat.

## Ringkasan

- NLP membuat komputer mengolah bahasa manusia.
- BERT cocok untuk tugas memahami teks, seperti klasifikasi teks dan NER.
- Teks diubah menjadi token, lalu angka, sebelum masuk ke model.
