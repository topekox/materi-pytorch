# Latihan

## Learning objectives

- Menguji pemahaman seluruh bab lewat percobaan.

## Pertanyaan pemahaman

1. Apa beda model A dan model B?
2. Mengapa MLM tidak memerlukan label?
3. Apa fungsi *attention mask*?
4. Mengapa macro F1 dipakai?
5. Apa yang dimaksud kebocoran data?

??? success "Jawaban"
    1. B lebih dulu diadaptasi dengan teks Ledo, A tidak.
    2. Targetnya adalah token asli dari teks itu sendiri.
    3. Agar model mengabaikan token isian.
    4. Tiap kelas diberi bobot sama, termasuk kelas yang datanya sedikit.
    5. Model sempat melihat data evaluasi sebelum dinilai.

## Percobaan

1. Latih tanpa GPU dengan 30 data saja untuk memastikan seluruh skrip berjalan.
2. Adaptasi dengan 25%, 50%, dan 100% korpus, lalu buat grafik macro F1.
3. Ulangi model A dan B dengan `indobenchmark/indobert-base-p1`.
4. Bandingkan hasil dengan dan tanpa bobot kelas.

Gunakan data validasi untuk percobaan, dan data uji hanya untuk pengaturan akhir.

## Ringkasan

- Mulai dari percobaan kecil, lalu perbesar.
- Catat setiap pengaturan yang dicoba.
