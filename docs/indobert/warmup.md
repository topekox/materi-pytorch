# Warmup

## Learning objectives

- Memahami mengapa *learning rate* dinaikkan bertahap.
- Menghitung jumlah langkah training dan *warmup*.
- Mengatur *warmup* pada `Trainer`.

## Pemanasan sebelum berlari

Di awal training, classifier masih acak. Kesalahannya besar, dan gradiennya bisa mengubah badan IndoBERT terlalu jauh.
**Warmup** memulai dari *learning rate* hampir nol, lalu menaikkannya bertahap sampai nilai tujuan. Setelah itu
*learning rate* diturunkan perlahan sampai akhir.

```python
def jadwal(langkah, total=100, warmup=10, lr=2e-5):
    if langkah < warmup:
        return lr * langkah / warmup                      # naik
    return lr * (total - langkah) / (total - warmup)      # turun

for s in [0, 5, 10, 55, 100]:
    print(f"langkah {s:>3}: {jadwal(s):.1e}")
```

```text title="Output"
langkah   0: 0.0e+00
langkah   5: 1.0e-05
langkah  10: 2.0e-05
langkah  55: 1.0e-05
langkah 100: 0.0e+00
```

*Learning rate* mencapai puncak di langkah 10, lalu turun lurus ke nol.

## Menghitung jumlah langkah

Satu **langkah** adalah satu pembaruan bobot, yaitu satu batch.

$$
\text{total langkah} = \left\lceil \frac{\text{jumlah data latih}}{\text{batch size}} \right\rceil \times \text{epoch}
$$

*Warmup* sering diambil sekitar **10%** dari total langkah. Paper IndoLEM, misalnya, memakai 10% pada beberapa tugasnya.

```python
import math

jumlah_data, batch_size, epoch = 2000, 16, 3
total = math.ceil(jumlah_data / batch_size) * epoch
warmup = round(0.1 * total)

print("Total langkah:", total)
print("Warmup       :", warmup)
```

```text title="Output"
Total langkah: 375
Warmup       : 38
```

!!! warning "Jangan menyalin angka mentah"
    Contoh di internet sering memakai `warmup_steps=500`. Dengan total 375 langkah, training selesai sebelum
    *learning rate* mencapai nilai tujuannya. Selalu hitung dari datamu.

## Di Trainer

```python
args = TrainingArguments(
    output_dir="hasil",
    num_train_epochs=3,
    learning_rate=2e-5,
    warmup_steps=38,
)
```

Penurunan lurus setelah *warmup* adalah jadwal bawaan `Trainer`.

## Latihan

Ada 800 data latih, *batch size* 32, dan 4 epoch. Berapa total langkah dan 10% *warmup*-nya?

??? success "Jawaban"
    800 / 32 = 25 langkah per epoch, sehingga totalnya 100 langkah dan *warmup* 10 langkah.

## Ringkasan

- *Warmup* menaikkan *learning rate* perlahan di awal.
- Sekitar 10% dari total langkah adalah titik awal yang umum.
- Hitung jumlah langkah dari ukuran datamu.
