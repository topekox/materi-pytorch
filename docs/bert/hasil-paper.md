# Hasil di Paper

## Learning objectives

- Mengenal benchmark yang dipakai BERT.
- Membaca tabel hasil dan percobaan ablasi.
- Menarik kesimpulan sesuai dengan buktinya.

## Benchmark yang dipakai

| Benchmark | Isi |
| --- | --- |
| **GLUE** | kumpulan tugas klasifikasi kalimat dan pasangan kalimat |
| **SQuAD 1.1** | tanya jawab, jawabannya selalu ada di paragraf |
| **SQuAD 2.0** | seperti di atas, tetapi sebagian pertanyaan tidak terjawab |
| **SWAG** | memilih kelanjutan cerita yang masuk akal |

Beberapa tugas di dalam GLUE:

| Nama | Pertanyaannya |
| --- | --- |
| MNLI | apakah kalimat B sejalan, bertentangan, atau netral terhadap A? |
| QNLI | apakah kalimat ini memuat jawaban pertanyaannya? |
| QQP | apakah dua pertanyaan bermaksud sama? |
| SST-2 | apakah sentimennya positif atau negatif? |
| MRPC | apakah dua kalimat saling memparafrasekan? |
| CoLA | apakah kalimat ini sesuai tata bahasa? |

## Hasil GLUE

Sebagian dari Table 1, data uji:

| Model | MNLI | QNLI | SST-2 | CoLA | MRPC | Rata-rata |
| --- | --- | --- | --- | --- | --- | --- |
| BiLSTM + ELMo + Attention | 76,4 | 79,8 | 90,4 | 36,0 | 84,9 | 71,0 |
| OpenAI GPT | 82,1 | 87,4 | 91,3 | 45,4 | 82,3 | 75,1 |
| BERT base | 84,6 | 90,5 | 93,5 | 52,1 | 88,9 | 79,6 |
| BERT large | 86,7 | 92,7 | 94,9 | 60,5 | 89,3 | 82,1 |

Satuannya tidak seragam: MRPC memakai F1, CoLA memakai korelasi Matthews, dan sisanya akurasi. Jadi, bandingkan angka dalam
satu **kolom**, bukan antarkolom.

Pembanding yang paling adil adalah GPT dan BERT **base**, karena ukuran keduanya dibuat setara. Bedanya terutama pada arah
baca dan tugas pre-training.

Abstrak paper menyebut skor GLUE 80,5%. Angka itu adalah skor resmi papan peringkat, sedangkan rata-rata di tabel tidak
mengikutkan satu tugas (WNLI).

Untuk tanya jawab, F1 terbaiknya 93,2 pada SQuAD 1.1 dan 83,1 pada SQuAD 2.0.

## Ablasi: bagian mana yang penting?

**Ablasi** berarti membuang satu bagian, lalu melihat apa yang terjadi. Table 5, data pengembangan, BERT base:

| Model | MNLI | QNLI | MRPC | SST-2 | SQuAD (F1) |
| --- | --- | --- | --- | --- | --- |
| BERT base lengkap | 84,4 | 88,4 | 86,7 | 92,7 | 88,5 |
| Tanpa NSP | 83,9 | 84,9 | 86,5 | 92,6 | 87,9 |
| Kiri ke kanan, tanpa NSP | 82,1 | 84,3 | 77,5 | 92,1 | 77,8 |
| Kiri ke kanan, tanpa NSP, ditambah BiLSTM | 82,1 | 84,1 | 75,7 | 91,6 | 84,9 |

Yang bisa dibaca:

1. **Dua arah sangat penting.** Bandingkan baris 2 dan 3: SQuAD turun lebih dari 10 poin. Untuk menandai akhir jawaban, model
   perlu mengetahui apa yang ada di sebelah kanannya.
2. **Tidak bisa ditambal belakangan.** Menambahkan BiLSTM di atas model satu arah menolong SQuAD, tetapi tetap kalah dan
   tidak membantu tugas lain.
3. **Dampaknya bergantung pada tugas.** SST-2 hampir tidak berubah. Kata seperti "buruk" sudah cukup menentukan sentimen,
   dari arah mana pun dibaca.

Poin ketiga berguna untuk praktik: untuk analisis sentimen sederhana, jangan berharap model rumit selalu unggul jauh.
Bandingkan dulu dengan *baseline*.

## Apakah lebih besar selalu lebih baik?

Table 6, rata-rata dari 5 kali pengulangan:

| Encoder | Ukuran vektor | Head | MNLI | MRPC | SST-2 |
| --- | --- | --- | --- | --- | --- |
| 3 | 768 | 12 | 77,9 | 79,8 | 88,4 |
| 6 | 768 | 12 | 81,9 | 84,8 | 91,3 |
| 12 | 768 | 12 | 84,4 | 86,7 | 92,9 |
| 24 | 1024 | 16 | 86,6 | 87,8 | 93,7 |

Hasilnya terus naik, bahkan pada MRPC yang hanya memiliki sekitar 3.600 contoh latih. Namun tambahannya makin kecil. Dari 3 ke
12 encoder, MNLI naik 6,5 poin. Dari base ke large, dengan parameter tiga kali lipat, naiknya 2,2 poin.

!!! note "Mengapa diulang 5 kali?"
    Hasil *fine-tuning* berubah sesuai *seed*, terutama pada data kecil. Selisih kurang dari satu poin dari sekali percobaan
    belum bisa dianggap perbaikan. Terapkan hal yang sama pada percobaanmu.

## Latihan

Seseorang menyimpulkan dari Table 5: "NSP selalu penting untuk semua model bahasa." Apa yang keliru?

??? success "Jawaban"
    Tabel itu hanya menguji BERT base dengan data dan pengaturan paper ini, dan pengaruhnya pun kecil pada sebagian tugas.
    RoBERTa kemudian menghapus NSP dengan pengaturan berbeda dan tetap memperoleh hasil yang baik.

## Ringkasan

- BERT base mengungguli GPT yang seukuran pada tugas-tugas GLUE di atas.
- Membaca dua arah adalah bagian terpenting, terutama untuk tanya jawab.
- Model lebih besar lebih baik, tetapi tambahannya makin kecil.
