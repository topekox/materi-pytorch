# Pelabelan

## Learning objectives

- Menyusun panduan pelabelan.
- Mengukur kesepakatan antar-penilai dengan Cohen's kappa.
- Menyimpan data berlabel.

## Panduan pelabelan

Tulis panduan sebelum mulai melabeli, berisi:

1. Definisi tiap label.
2. Contoh yang jelas dan contoh yang membingungkan.
3. Aturan kasus sulit, misalnya sindiran atau kalimat berisi pujian dan keluhan sekaligus.

Penilai sebaiknya penutur Kaili Ledo, minimal dua orang yang bekerja **terpisah**.

## Cohen's kappa

Persentase sama saja bisa menipu, karena dua orang bisa sepakat secara kebetulan. **Kappa** mengoreksinya:

$$
\kappa = \frac{p_o - p_e}{1 - p_e}
$$

$p_o$ adalah proporsi kesepakatan yang teramati, dan $p_e$ proporsi kesepakatan jika menebak acak sesuai sebaran label.

**Contoh hitungan** (dua label): dari 100 kalimat, kedua penilai sepakat pada 80, sehingga $p_o = 0{,}8$. Masing-masing
memberi 50 label positif dan 50 negatif, sehingga $p_e = 0{,}5$. Maka $\kappa = (0{,}8 - 0{,}5) / 0{,}5 = 0{,}6$.

```python
from sklearn.metrics import cohen_kappa_score

penilai_1 = [0, 1, 2, 2, 0, 1]
penilai_2 = [0, 1, 2, 1, 0, 1]
print(cohen_kappa_score(penilai_1, penilai_2))
```

Makin dekat ke 1, makin konsisten. Jika rendah, perbaiki panduan lalu label ulang. Perbedaan yang tersisa diputuskan
lewat diskusi atau penilai ketiga.

## Format akhir

```text
text,label
"<kalimat Ledo>",2
"<kalimat Ledo>",0
```

Angka mengikuti daftar: 0 negatif, 1 netral, 2 positif.

## Latihan

Minta dua orang melabeli 30 kalimat yang sama, hitung kappa-nya, lalu bahas kalimat yang berbeda.

## Ringkasan

- Panduan tertulis membuat label konsisten.
- Laporkan kappa, jumlah penilai, dan cara menyelesaikan perbedaan.
- Data berlabel disimpan sebagai CSV `text,label`.
