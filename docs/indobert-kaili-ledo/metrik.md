# Metrik

## Learning objectives

- Menghitung accuracy, precision, recall, dan F1.
- Memahami mengapa memakai macro F1.

## Confusion matrix

**Contoh hitungan**, bukan hasil model. Baris adalah label asli, kolom adalah prediksi.

| Asli \ Prediksi | positif | negatif | netral | Jumlah |
| --- | --- | --- | --- | --- |
| **positif** | 45 | 2 | 3 | 50 |
| **negatif** | 8 | 10 | 2 | 20 |
| **netral** | 7 | 0 | 23 | 30 |
| **Jumlah** | 60 | 12 | 28 | 100 |

## Rumus

- **Accuracy**: tebakan benar dibagi seluruh data.
- **Precision**: dari yang ditebak kelas X, berapa yang benar.
- **Recall**: dari yang benar-benar kelas X, berapa yang ditemukan.
- **F1**: $2 \cdot \dfrac{P \cdot R}{P + R}$.

| Kelas | Precision | Recall | F1 |
| --- | --- | --- | --- |
| positif | 45/60 = 0,750 | 45/50 = 0,900 | 0,818 |
| negatif | 10/12 = 0,833 | 10/20 = 0,500 | 0,625 |
| netral | 23/28 = 0,821 | 23/30 = 0,767 | 0,793 |

Accuracy = 78/100 = 0,780. **Macro F1** = rata-rata F1 ketiga kelas = 0,745.

## Mengapa macro F1?

Macro F1 memberi bobot sama untuk tiap kelas. Pada contoh di atas, separuh data negatif salah ditebak. Accuracy tidak
memperlihatkannya sejelas recall dan F1.

Dasar metrik ini ada di [Metrik Klasifikasi](../pytorch-classification/metrik-klasifikasi.md).

## Latihan

Hitung F1 jika sebuah kelas memiliki precision 0,6 dan recall 0,6.

??? success "Jawaban"
    0,6.

## Ringkasan

- Laporkan macro F1 sebagai metrik utama, disertai precision, recall, dan accuracy.
- Lihat juga angka per kelas.
