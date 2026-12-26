# Masalah Umum

## Learning objectives

- Mengenali kesalahan yang sering terjadi.
- Mengetahui langkah pertama untuk memperbaikinya.

## Saat menjalankan kode

| Gejala | Kemungkinan penyebab | Coba lakukan |
| --- | --- | --- |
| `CUDA out of memory` | batch atau kalimat terlalu besar | kecilkan `per_device_train_batch_size` atau `max_length` |
| Argumen `eval_strategy` tidak dikenal | versi `transformers` lama | perbarui pustaka |
| Galat *index out of range* | teks lebih dari 512 token, atau tokenizer berbeda dari model | pakai `truncation=True` dan nama model yang sama |
| Galat pada label | label di luar 0 sampai jumlah kelas dikurangi 1 | periksa `num_labels` dan isi kolom `label` |
| Training sangat lambat | berjalan di CPU | periksa `torch.cuda.is_available()` |

Jika *batch size* terpaksa kecil, `gradient_accumulation_steps` mengumpulkan gradien beberapa batch sebelum memperbarui bobot.
Batch 8 dengan akumulasi 2 setara dengan batch efektif 16. Jumlah pembaruannya ikut berkurang, jadi hitung ulang *warmup*.

## Saat hasilnya aneh

| Gejala | Yang perlu diperiksa |
| --- | --- |
| Semua ditebak satu kelas | sebaran kelas, *learning rate*, kebenaran label |
| Skor hampir sempurna | data ganda di latih dan uji, atau data tiruan |
| Validasi memburuk, latih membaik | overfitting, kurangi epoch |
| Skor berubah tiap dijalankan | jalankan beberapa *seed*, laporkan rata-ratanya |

## Uji cepat sebelum training lama

1. Jalankan dengan sekitar 50 data untuk memastikan kode selesai tanpa galat.
2. Latih pada 20 data yang sama sampai *loss*-nya sangat kecil. Jika tidak bisa, kemungkinan ada kesalahan pada kode atau label.
3. Baru gunakan seluruh data.

## Ringkasan

- Kebanyakan galat berasal dari memori, versi pustaka, panjang teks, atau label.
- Skor yang terlalu bagus juga perlu dicurigai.
- Uji dengan data kecil sebelum training lama.
