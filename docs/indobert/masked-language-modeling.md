# Masked Language Modeling

## Learning objectives

- Memahami bagaimana BERT belajar bahasa tanpa label.
- Memahami aturan 15% dan 80/10/10.
- Membedakan pre-training dan *fine-tuning*.

## Belajar dari soal isian

Coba isi bagian yang kosong:

> Setiap pagi ayah minum secangkir ____ panas.

Kamu mungkin menjawab "kopi" atau "teh", bukan "meja". Untuk menebaknya, kamu perlu memahami kosakata, tata bahasa, dan
sedikit pengetahuan tentang dunia. **Masked language modeling (MLM)** melatih BERT dengan soal isian seperti ini dalam
jumlah sangat banyak.

Soalnya dibuat otomatis: ambil teks, sembunyikan sebagian token, lalu gunakan token aslinya sebagai jawaban. Tidak ada
manusia yang perlu memberi label. Cara ini disebut *self-supervised learning*.

## Aturan menyembunyikan token

Pada setiap teks, **15%** token dipilih secara acak. Token yang terpilih diperlakukan begini:

| Porsi | Perlakuan | Contoh untuk "kopi" |
| --- | --- | --- |
| 80% | diganti `[MASK]` | minum `[MASK]` panas |
| 10% | diganti token acak | minum *sepatu* panas |
| 10% | dibiarkan | minum kopi panas |

Mengapa tidak selalu `[MASK]`? Karena saat dipakai sungguhan, `[MASK]` tidak pernah muncul. Dengan campuran ini, model juga
belajar membuat representasi yang baik untuk token biasa.

Untuk 1.000 token, hitungannya:

```python
total = 1000
terpilih = total * 15 // 100

print("Dipilih        :", terpilih)
print("Menjadi [MASK] :", terpilih * 80 // 100)
print("Token acak     :", terpilih * 10 // 100)
print("Dibiarkan      :", terpilih * 10 // 100)
```

```text title="Output"
Dipilih        : 150
Menjadi [MASK] : 120
Token acak     : 15
Dibiarkan      : 15
```

*Loss* hanya dihitung pada 150 token terpilih itu.

## Next sentence prediction

Paper BERT asli memakai tugas kedua, **next sentence prediction (NSP)**: diberi dua kalimat, tebak apakah kalimat kedua
memang lanjutan kalimat pertama. Setengah contohnya benar berurutan dan setengahnya diambil acak. Tidak semua turunan BERT
memakai NSP, seperti yang akan kita lihat pada IndoBERT.

## Pre-training dan fine-tuning

| | Pre-training | Fine-tuning |
| --- | --- | --- |
| Tujuan | memahami bahasa | mengerjakan satu tugas |
| Data | teks sangat banyak, tanpa label | data berlabel, jauh lebih sedikit |
| Tugas | menebak token tersembunyi | misalnya menentukan sentimen |
| Yang mengerjakan | pembuat IndoBERT | **kita** |

Analoginya, pre-training seperti sekolah umum, sedangkan *fine-tuning* seperti pelatihan kerja singkat.

## Ringkasan

- MLM adalah soal isian yang dibuat otomatis dari teks.
- 15% token dipilih, lalu diperlakukan dengan aturan 80/10/10.
- Kita memakai hasil pre-training orang lain dan hanya melakukan *fine-tuning*.
