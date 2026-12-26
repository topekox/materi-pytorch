# Paper IndoBERT

## Learning objectives

- Mengetahui bahwa ada dua model bernama IndoBERT.
- Membandingkan data dan cara pelatihannya.
- Memilih serta menyitasi model dengan benar.

## Mengapa perlu IndoBERT?

BERT asli dilatih dengan teks bahasa Inggris. Vocabulary dan pengetahuannya tidak cocok untuk bahasa Indonesia. IndoBERT
memakai arsitektur yang sama, tetapi belajar dari teks Indonesia.

Pada tahun 2020, dua kelompok peneliti menerbitkan model dengan nama yang sama.

## Dua paper

> **IndoLEM**: Koto, F., Rahimi, A., Lau, J. H., dan Baldwin, T. (2020). *IndoLEM and IndoBERT: A Benchmark Dataset and
> Pre-trained Language Model for Indonesian NLP*. COLING. [arXiv:2011.00677](https://arxiv.org/abs/2011.00677)

> **IndoNLU**: Wilie, B., dkk. (2020). *IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language
> Understanding*. AACL-IJCNLP. [arXiv:2009.05387](https://arxiv.org/abs/2009.05387)

| | IndoLEM | IndoNLU |
| --- | --- | --- |
| Nama di Hugging Face | `indolem/indobert-base-uncased` | `indobenchmark/indobert-base-p1` |
| Data pre-training | lebih dari 220 juta kata | Indo4B, sekitar 4 miliar kata |
| Sumber | Wikipedia, berita, korpus web | beragam, termasuk teks percakapan dan media sosial |
| Vocabulary | 31.923 token | 30.522 token |
| Ukuran tersedia | base | base dan large, juga versi *lite* |
| NSP | tidak dipakai | data disiapkan untuk NSP |

Akhiran `p1` dan `p2` pada IndoNLU berarti fase pelatihan. Fase pertama memakai panjang maksimum 128 token, dan fase kedua
melanjutkannya dengan 512 token.

## Apa itu benchmark?

Kedua paper juga menyediakan **benchmark**, yaitu kumpulan tugas dan dataset untuk membandingkan model secara adil. IndoNLU
berisi 12 tugas. Salah satunya **SmSA**, analisis sentimen dengan tiga label: positif, negatif, dan netral. Sentimen di
IndoLEM hanya memakai dua label.

Skor kedua paper tidak bisa dibandingkan langsung, karena dataset dan pengaturannya berbeda.

## Mana yang dipilih?

| Keadaan | Saran awal |
| --- | --- |
| Baru belajar | pilih salah satu, pahami alurnya |
| Teks percakapan atau media sosial | coba IndoNLU, karena data latihnya mencakup teks semacam itu |
| Penelitian | uji **keduanya** pada data validasi, lalu pilih berdasarkan hasil |

Bab ini memakai `indolem/indobert-base-uncased`. Mengganti model cukup dengan mengganti namanya di kode.

!!! warning "Saat menulis laporan"
    Jangan hanya menulis "menggunakan IndoBERT". Tulis nama lengkap modelnya dan sitasi paper yang sesuai.

## Latihan

Seorang peneliti memakai `indobenchmark/indobert-base-p2`. Paper mana yang harus disitasi?

??? success "Jawaban"
    Wilie dkk. (2020), paper IndoNLU.

## Ringkasan

- Ada dua IndoBERT: dari IndoLEM dan dari IndoNLU.
- Arsitekturnya sama-sama BERT, tetapi data dan vocabulary-nya berbeda.
- Pilih berdasarkan hasil validasi dan sebutkan namanya dengan lengkap.
