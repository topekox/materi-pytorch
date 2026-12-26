# Learning Rate

## Learning objectives

- Memahami pengaruh *learning rate*.
- Mengetahui mengapa *fine-tuning* memakai nilai sekitar 2e-5.
- Memilih nilai dengan data validasi.

## Besar langkah

*Learning rate* menentukan seberapa jauh bobot berubah pada setiap langkah. Bayangkan menuruni bukit dalam kabut. Langkah
terlalu besar membuatmu melompati lembah, dan langkah terlalu kecil membuatmu lama sampai.

Contoh berikut mencari nilai terendah $w^2$, yaitu $w = 0$. Turunannya $2w$.

```python
def turun(lr, langkah=5):
    w = 1.0
    for _ in range(langkah):
        w = w - lr * 2 * w
    return round(w, 4)

for lr in [0.001, 0.1, 1.1]:
    print(f"lr={lr}: w = {turun(lr)}")
```

```text title="Output"
lr=0.001: w = 0.99
lr=0.1: w = 0.3277
lr=1.1: w = -2.4883
```

- `0.001` hampir tidak bergerak.
- `0.1` mendekati 0.
- `1.1` malah menjauh dari 0.

Angka yang cocok berbeda untuk setiap masalah. `0.1` baik untuk contoh ini, tetapi jauh terlalu besar untuk BERT.

## Mengapa 2e-5?

`2e-5` adalah penulisan singkat dari 0,00002.

- Bobot IndoBERT **sudah baik**. Kita hanya perlu menggesernya sedikit.
- Langkah besar bisa merusak pengetahuan hasil pre-training.
- Paper BERT menyarankan 5e-5, 3e-5, atau 2e-5.

Bandingkan dengan `1e-3` yang sering dipakai untuk melatih model kecil dari nol: nilainya 50 kali lebih besar.

## Cara memilih

1. Mulai dari `2e-5` dengan 3 epoch.
2. Coba `3e-5` dan `5e-5` dengan pengaturan lain tetap sama.
3. Pilih yang memberi macro F1 **validasi** terbaik.

| Gejala | Kemungkinan | Tindakan |
| --- | --- | --- |
| *Loss* melonjak atau tidak turun | learning rate terlalu besar | kecilkan |
| *Loss* turun sangat lambat | terlalu kecil atau epoch kurang | besarkan sedikit atau tambah epoch |
| *Loss* latih turun, validasi naik | overfitting | kurangi epoch atau tambah data |

## Ringkasan

- *Learning rate* adalah besar langkah perubahan bobot.
- *Fine-tuning* memakai nilai kecil agar pengetahuan lama terjaga.
- Mulai dari 2e-5, lalu pilih berdasarkan data validasi.
