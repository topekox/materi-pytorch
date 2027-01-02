# Apa itu Fine-Tuning

## Learning objectives

- Menjelaskan apa itu *fine-tuning* dan apa yang berubah pada model.
- Membedakan *fine-tuning* dengan *feature extraction*.
- Mengetahui risiko *catastrophic forgetting*.
- Mengenal empat pengaturan yang akan dibahas.

## Gagasannya

**Fine-tuning adalah melatih lagi model yang sudah terlatih, dengan data milik kita, agar cocok untuk satu tugas khusus.**

*Fine-tuning* secara harfiah berarti "penyetelan halus". Modelnya tidak dibuat dari awal. Bobot yang sudah ada hanya disetel
sedikit.

Bayangkan seorang juru masak berpengalaman yang pindah ke restoran baru. Ia tidak belajar memasak dari awal, cukup belajar
menu restoran itu.

| Juru masak | IndoBERT |
| --- | --- |
| Bertahun-tahun belajar memasak | pre-training dengan teks bahasa Indonesia yang sangat banyak |
| Belajar menu restoran baru | *fine-tuning* dengan data berlabel milik kita |
| Siap melayani pesanan | siap menebak sentimen: negatif, netral, positif |

## Apa yang terjadi pada model?

![Tiga tahap: pre-training, fine-tuning dengan data berlabel, lalu siap dipakai. Di bawahnya, bobot digambarkan sebagai tombol yang disetel](../assets/images/indobert-fine-tuning.svg)

1. **Ambil model pre-trained.** Bobotnya sudah menyimpan pengetahuan tentang bahasa Indonesia.
2. **Pasang classifier baru** untuk tugas kita, misalnya 3 kelas sentimen. Bagian ini belum tahu apa-apa.
3. **Latih dengan data berlabel**, misalnya "pelayanannya ramah" → positif. Langkahnya sama dengan training biasa: *forward pass*,
   hitung *loss*, *backpropagation*, lalu perbarui bobot.
4. **Hasilnya**: classifier belajar tugasnya, sedangkan bobot IndoBERT bergeser sedikit. Pada gambar, tombol biru hanya
   diputar sedikit dari posisi semula, sedangkan tombol oranye dicari posisinya dari awal.

Jadi, *fine-tuning* bukan jenis training yang berbeda. Yang berbeda adalah **titik awalnya**.

## Mengapa titik awal penting?

Contoh kecil ini hanya punya satu bobot, dan nilai yang benar adalah 2,3. Model pertama mulai dari 0. Model kedua mulai dari 2,0
karena sudah pernah dilatih untuk tugas yang mirip.

```python
def latih(w, langkah, lr=0.05):
    data = [(1, 2.3), (2, 4.6), (3, 6.9)]      # data tugas baru: y = 2.3 * x
    for _ in range(langkah):
        grad = sum(2 * (w * x - y) * x for x, y in data) / len(data)
        w = w - lr * grad
    return w

for nama, awal in [("dari nol", 0.0), ("fine-tuning", 2.0)]:
    print(f"{nama:12} awal {awal:.2f} -> setelah 3 langkah {latih(awal, 3):.2f}")
```

```text title="Output"
dari nol     awal 0.00 -> setelah 3 langkah 1.95
fine-tuning  awal 2.00 -> setelah 3 langkah 2.25
```

Dengan data dan jumlah langkah yang sama, model kedua sudah jauh lebih dekat ke 2,3. IndoBERT punya lebih dari seratus juta bobot,
tetapi gagasannya sama: karena awalnya sudah baik, data dan waktu yang dibutuhkan jauh lebih sedikit.

??? question "Apakah memakai model untuk menebak juga disebut fine-tuning?"
    Tidak. Saat menebak (*inference*), bobot model tidak berubah. Disebut *fine-tuning* hanya jika bobotnya dilatih lagi.

??? question "Mengapa tidak langsung memakai IndoBERT tanpa fine-tuning?"
    Classifier-nya masih acak, sehingga tebakan sentimennya juga asal. IndoBERT paham bahasa, tetapi belum pernah diberi tahu
    kalimat mana yang kita anggap positif atau negatif.

## Dua cara memakai model pre-trained

| | Feature extraction | Fine-tuning |
| --- | --- | --- |
| Badan IndoBERT | dibekukan | ikut dilatih |
| Classifier | dilatih | dilatih |
| Kecepatan | cepat | lebih lambat |
| Hasil | sering lebih rendah | sering lebih baik jika datanya cukup |

Pada BERT, *fine-tuning* seluruh model adalah cara yang umum dan dipakai di paper aslinya. Dasarnya ada di
[Jenis Transfer Learning](../pytorch-transfer-learning/jenis-transfer-learning.md).

Jika ingin mencoba membekukan badannya:

```python
for p in model.base_model.parameters():
    p.requires_grad = False
```

## Risiko: lupa pengetahuan lama

Jika bobot diubah terlalu besar, pengetahuan dari pre-training rusak. Ini disebut **catastrophic forgetting**. Risikonya
besar di awal training, karena classifier masih acak dan kesalahannya besar.

Empat pengaturan berikut membantu mencegahnya dan membuat training stabil:

| Pengaturan | Peran |
| --- | --- |
| [Learning Rate](learning-rate.md) | seberapa besar langkah perubahan |
| [AdamW](adamw.md) | bagaimana bobot diperbarui |
| [Warmup](warmup.md) | memulai dengan langkah kecil |
| [Kelas Tidak Seimbang](kelas-tidak-seimbang.md) | agar kelas kecil tidak diabaikan |

## Ringkasan

- *Fine-tuning* = melatih lagi model yang sudah terlatih dengan data berlabel milik kita, untuk satu tugas khusus.
- Langkah training-nya sama. Bedanya ada di titik awal: bobotnya sudah baik, jadi cukup disetel sedikit.
- Perubahan terlalu besar bisa merusak pengetahuan lama.
- *Learning rate* kecil dan *warmup* membantu mencegahnya.
