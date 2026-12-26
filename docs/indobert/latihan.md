# Latihan

## Learning objectives

- Menguji pemahaman seluruh bab.
- Berlatih mengubah satu hal dalam satu percobaan.

## Pertanyaan

1. Apa arti `##` pada `##nya`?
2. Apa beda *attention mask* dan token `[MASK]`?
3. Mengapa klasifikasi kalimat memakai vektor `[CLS]`?
4. Dalam MLM, berapa persen token yang dipilih?
5. Sebutkan dua IndoBERT dan paper asalnya.
6. Mengapa *learning rate* untuk *fine-tuning* kecil?
7. Ada 1.600 data latih, batch 16, dan 3 epoch. Berapa langkah *warmup* 10%?
8. Model mendapat accuracy 0,9 tetapi macro F1 0,47. Apa yang mungkin terjadi?

??? success "Jawaban"
    1. Potongan itu menyambung ke potongan sebelumnya.
    2. *Attention mask* menandai isian yang diabaikan. `[MASK]` menggantikan kata yang harus ditebak.
    3. Vektor itu dilatih menjadi rangkuman seluruh kalimat.
    4. 15%.
    5. IndoLEM (Koto dkk., 2020) dan IndoNLU (Wilie dkk., 2020).
    6. Agar pengetahuan hasil pre-training tidak rusak.
    7. 1.600 / 16 × 3 = 300 langkah, sehingga *warmup* 30 langkah.
    8. Kelas tidak seimbang, dan kelas kecil hampir tidak pernah ditebak dengan benar.

## Praktik

Ubah **satu hal saja** pada setiap percobaan, lalu bandingkan macro F1 validasi.

1. Jalankan `latih.py` dengan data mini sampai selesai.
2. Ganti `ulasan.csv` dengan data nyata yang kamu miliki.
3. Bandingkan *learning rate* 2e-5, 3e-5, dan 5e-5.
4. Bandingkan dengan dan tanpa bobot kelas.
5. Ganti `MODEL` menjadi `indobenchmark/indobert-base-p1`.

Catat hasilnya dalam tabel:

| Percobaan | Model | Learning rate | Bobot kelas | Macro F1 validasi |
| --- | --- | --- | --- | --- |
| 1 | | | | |

## Ringkasan

- Ubah satu pengaturan setiap kali agar penyebab perubahannya jelas.
- Data uji hanya dipakai untuk pengaturan akhir.
