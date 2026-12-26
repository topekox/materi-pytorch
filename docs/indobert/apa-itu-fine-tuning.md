# Apa itu Fine-Tuning

## Learning objectives

- Memahami *fine-tuning* dan bedanya dengan *feature extraction*.
- Mengetahui risiko *catastrophic forgetting*.
- Mengenal empat pengaturan yang akan dibahas.

## Gagasannya

IndoBERT sudah memahami bahasa Indonesia, tetapi belum tahu tugas kita. **Fine-tuning** melanjutkan pelatihannya dengan data
berlabel milik kita, sehingga bobotnya sedikit menyesuaikan diri.

Bayangkan seorang juru masak berpengalaman yang pindah ke restoran baru. Ia tidak belajar memasak dari awal, cukup belajar
menu restoran itu.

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

- *Fine-tuning* melatih seluruh model dengan data berlabel milik kita.
- Perubahan terlalu besar bisa merusak pengetahuan lama.
- *Learning rate* kecil dan *warmup* membantu mencegahnya.
