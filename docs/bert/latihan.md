# Latihan

## Learning objectives

- Menguji pemahaman seluruh bab.
- Berlatih menghitung tanpa bantuan model.
- Mengubah kode BERT dan memprediksi akibatnya.

## Pertanyaan konsep

1. Mengapa model bahasa biasa tidak bisa begitu saja dibuat dua arah?
2. Apa perbedaan query, key, dan value?
3. Mengapa skor dibagi $\sqrt{d_k}$, bukan $d_k$?
4. Apa yang terjadi jika BERT tidak memiliki *position embedding*?
5. Apa perbedaan *attention mask* dan `[MASK]`?
6. Mengapa `[PAD]` ditutup sebelum softmax, bukan sesudahnya?
7. Di mana letak LayerNorm pada BERT, dan apa bedanya dengan ViT?
8. Mengapa jumlah parameter yang sama belum membuktikan dua model identik?
9. Untuk apa label -100?
10. Mengapa RoBERTa menghapus NSP?

??? success "Jawaban"
    1. Token yang harus ditebak akan terlihat, langsung atau lewat token lain di lapisan berikutnya.
    2. Query adalah yang dicari, key yang dicocokkan, dan value yang diambil.
    3. Variansi skor adalah $d_k$. Membagi dengan $\sqrt{d_k}$ mengembalikannya menjadi 1.
    4. Urutan kata tidak terlihat. "Anjing mengejar kucing" dan "kucing mengejar anjing" menjadi sama.
    5. *Attention mask* menandai isian yang diabaikan. `[MASK]` adalah token pengganti kata yang harus ditebak.
    6. Agar bobot token asli tetap berjumlah 1.
    7. Setelah penjumlahan residual (*post-norm*). ViT menaruhnya sebelum sublapisan (*pre-norm*).
    8. Urutan operasi, `eps`, dan jenis aktivasi bisa berbeda tanpa mengubah jumlah parameter.
    9. Menandai posisi yang tidak dihitung dalam *loss*.
    10. Percobaan mereka menunjukkan training tanpa NSP sama baik atau lebih baik, dan tugas itu relatif mudah.

## Hitungan

1. Satu query $q = [1, 2]$, dengan $k_1 = [1, 1]$, $k_2 = [2, 0]$, dan $d_k = 2$. Hitung skor dan bobotnya.
2. Berapa parameter satu encoder dengan ukuran vektor 256 dan *feed-forward* 1.024?
3. Berapa bentuk matriks bobot untuk batch 8, 12 head, dan 64 token?
4. Berapa *loss* MLM awal yang wajar jika vocabulary-nya 31.923 token?

Coba kerjakan dulu, lalu cocokkan dengan kode berikut.

```python
from math import exp, log, sqrt

q, keys = [1, 2], [[1, 1], [2, 0]]
skor = [sum(a * b for a, b in zip(q, k)) for k in keys]
e = [exp(s / sqrt(2)) for s in skor]
print("1.", skor, [round(x / sum(e), 3) for x in e])

H, F = 256, 1024
print("2.", 4 * (H * H + H) + (H * F + F) + (F * H + H) + 4 * H)
print("3.", [8, 12, 64, 64], "=", 8 * 12 * 64 * 64, "angka")
print("4.", round(log(31923), 2))
```

??? success "Jawaban"
    ```text title="Output"
    1. [3, 2] [0.67, 0.33]
    2. 789760
    3. [8, 12, 64, 64] = 393216 angka
    4. 10.37
    ```

## Praktik

Kerjakan dengan model yang kamu bangun di bab ini.

1. **Pre-norm**: ubah `EncoderBERT` menjadi *pre-norm*, lalu muat bobot asli seperti di
   [Memuat Bobot Asli](bobot-asli.md). Apakah ada error? Seberapa besar selisihnya?
2. **Tanpa posisi**: hapus *position embedding* dari `EmbeddingBERT`, lalu bandingkan vektor "anjing" pada "anjing mengejar
   kucing" dan "kucing mengejar anjing".
3. **Lihat bobot**: ambil `bobot` dari lapisan terakhir untuk satu kalimat, lalu gambar sebagai *heatmap* dengan `matplotlib`.
4. **NSP**: tambahkan NSP pada [BERT Mini](bert-mini.md) memakai fungsi `buat_pasangan`.
5. **Masking satu kata utuh**: ubah `buat_soal_mlm` agar semua kepingan milik satu kata disembunyikan bersama.

??? tip "Petunjuk"
    1. Tidak ada error, karena nama dan bentuk parameternya sama. Keluarannya yang berbeda.
    2. Panggil `.eval()` lebih dulu. Tanpa posisi, kedua vektornya sama sampai ketelitian hitungan.
    3. Bentuknya `[1, 12, L, L]`. Pilih satu head, atau rata-ratakan pada dimensi head.
    4. Panjang maksimumnya perlu ditambah, dan `token_type_ids` harus diberikan.
    5. Pakai `word_ids()` untuk mengetahui kepingan mana yang berasal dari kata yang sama.

## Ringkasan

- Jika semua pertanyaan terjawab, kamu memahami isi BERT, bukan hanya cara memanggilnya.
- Mengubah satu bagian lalu mengamati akibatnya adalah cara belajar yang paling melekat.
