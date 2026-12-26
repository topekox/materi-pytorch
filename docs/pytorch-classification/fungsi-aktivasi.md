# Fungsi Aktivasi

## Learning objectives

- Memahami apa itu fungsi aktivasi dan mengapa model membutuhkannya.
- Meniru fungsi ReLU dan sigmoid dengan operasi tensor.
- Memahami bahwa jaringan saraf adalah tumpukan fungsi linear dan non-linear.
- Memahami mengapa memakai layer bawaan PyTorch lebih baik.

Jaringan saraf tidak diberi tahu pola apa yang harus dipelajari. Ia diberi **alat** (fungsi linear dan non-linear) lalu
mencari sendiri pola terbaik. Jaringan kita hanya empat sampai lima layer, tetapi prinsipnya sama untuk jaringan yang jauh
lebih besar. Mari kita tiru fungsi aktivasinya dari nol.

![ReLU dan sigmoid](../assets/images/activation-functions.svg)

## Apa itu fungsi aktivasi?

**Fungsi aktivasi** adalah fungsi matematika kecil yang dipasang **di antara layer** dan diterapkan pada keluaran setiap
layer. Ia mengubah angka yang keluar dari `nn.Linear` sebelum angka itu masuk ke layer berikutnya.

Dua yang paling sering dipakai:

- **ReLU**: `max(0, x)`. Angka negatif menjadi 0, angka positif dibiarkan apa adanya.
- **Sigmoid**: menekan angka apa pun ke rentang 0 sampai 1. Biasa dipakai di output klasifikasi biner untuk
  mengubah logit menjadi probabilitas.

Di PyTorch, ReLU dipasang seperti layer biasa:

```python
self.relu = nn.ReLU()

def forward(self, x):
    return self.layer_3(self.relu(self.layer_2(self.relu(self.layer_1(x)))))
```

## Mengapa harus dipakai?

Tanpa fungsi aktivasi, model hanya bisa menggambar **garis lurus**.

`nn.Linear` menghitung `y = x·W + b`, yaitu transformasi linear. Jika beberapa layer linear ditumpuk tanpa apa pun di
antaranya, hasilnya tetap **satu transformasi linear**. Contoh sederhananya:

```text
layer 1: a = 2x
layer 2: b = 3a  →  b = 6x
```

Dua layer itu sama saja dengan satu layer `6x`. Sebanyak apa pun layer atau hidden unit yang ditambahkan, kemampuan
modelnya tidak bertambah. Inilah yang terjadi pada `model_1`: ia punya tiga layer, tetapi semuanya linear, sehingga
decision boundary-nya tetap garis lurus dan akurasinya macet di sekitar 50% pada data lingkaran.

Fungsi aktivasi menambahkan **non-linearitas**. ReLU membengkokkan keluaran (nilai negatif dipotong menjadi 0), sehingga
tumpukan layer tidak lagi bisa disederhanakan menjadi satu layer. Gabungan banyak bengkokan kecil ini membuat model
mampu membentuk batas yang melengkung.

| | Tanpa fungsi aktivasi | Dengan fungsi aktivasi (ReLU) |
| --- | --- | --- |
| Bentuk fungsi | Linear, berapa pun jumlah layernya | Non-linear |
| Decision boundary | Garis lurus | Bisa melengkung |
| Data lingkaran | Tidak bisa dipisahkan | Bisa dipelajari |

??? example "Lihat hitungan contoh suhu ruangan"
    Misalkan model harus memberi nilai kenyamanan ruangan: 5 pada 20° (kedinginan), 10 pada 25° (pas), dan 5 pada 30°
    (kepanasan). Nilainya naik lalu turun, sehingga tidak bisa digambarkan dengan satu garis lurus.

    ![Garis lurus tidak mengenai tiga titik, garis berbelok mengenai ketiganya](../assets/images/relu-garis.svg)

    Aturan penilaiannya sederhana: **mulai dari 10, lalu kurangi 1 untuk setiap derajat yang meleset dari 25°**.

    Suhu bisa meleset ke dua arah, jadi kita hitung dua potongan:

    - **Potongan panas** = ReLU(suhu - 25)
    - **Potongan dingin** = ReLU(25 - suhu)

    Ingat aturan ReLU: angka negatif menjadi 0.

    **Suhu 30° (kepanasan)**

    ```text
    Potongan panas : 30 - 25 =  5  -> positif, tetap 5
    Potongan dingin: 25 - 30 = -5  -> negatif, jadi 0
    Nilai          : 10 - 5 - 0 = 5
    ```

    **Suhu 20° (kedinginan)**

    ```text
    Potongan panas : 20 - 25 = -5  -> negatif, jadi 0
    Potongan dingin: 25 - 20 =  5  -> positif, tetap 5
    Nilai          : 10 - 0 - 5 = 5
    ```

    **Suhu 25° (pas)**

    ```text
    Potongan panas : 25 - 25 = 0
    Potongan dingin: 25 - 25 = 0
    Nilai          : 10 - 0 - 0 = 10
    ```

    Jika ketiga hitungan itu dirangkum dalam tabel:

    | Suhu | Keadaan | Potongan panas | Potongan dingin | Nilai |
    | --- | --- | --- | --- | --- |
    | 20° | kedinginan | 0 (mati) | 5 | 10 - 0 - 5 = **5** |
    | 25° | pas | 0 (mati) | 0 (mati) | 10 - 0 - 0 = **10** |
    | 30° | kepanasan | 5 | 0 (mati) | 10 - 5 - 0 = **5** |

    **Bagaimana jika tanpa ReLU?** Angka negatif tidak diubah menjadi 0. Untuk suhu 30°:

    ```text
    Potongan panas :  5
    Potongan dingin: -5
    Nilai          : 10 - 5 - (-5) = 10   -> salah, seharusnya 5
    ```

    Potongan -5 malah **menambah** nilai dan menghapus potongan panas. Akibatnya semua suhu mendapat nilai 10. ReLU mencegahnya
    dengan mematikan potongan yang tidak berlaku.

    Pada model kita, tiap hidden unit yang diikuti ReLU bekerja dengan cara serupa: aktif di satu sisi garis dan mati di sisi
    lainnya. Gabungan banyak hidden unit dengan arah garis berbeda dapat mengurung lingkaran bagian dalam, sesuatu yang tidak
    bisa dilakukan satu garis lurus.

Fungsi aktivasi di antara layer tersembunyi (ReLU) punya tugas berbeda dari aktivasi di output (sigmoid atau softmax).
Aktivasi di output mengubah logit menjadi probabilitas. Pada kode kita, langkah itu dilakukan di luar model
(`torch.sigmoid(y_logits)`) karena `BCEWithLogitsLoss` meminta logit.

Di sub-bab berikutnya kita buktikan sendiri: `CircleModelV2` hanya menambahkan `nn.ReLU()` di antara layer, tanpa mengubah
jumlah layer atau hidden unit, dan model mulai bisa belajar pola melingkar.

## Tensor contoh

```python
A = torch.arange(-10, 10, 1, dtype=torch.float32)
A.dtype
```

```text title="Output"
torch.float32
```

Tanpa `dtype`, `torch.arange` dengan langkah bilangan bulat menghasilkan `torch.int64`. Kita pakai `float32` agar fungsi
yang dibuat tidak error. Plot `A` adalah **garis lurus** (linear):

```python
plt.plot(A);
```

![Grafik hasil plot](../assets/images/output-fungsi-aktivasi-1.png)

## ReLU

`nn.ReLU` mengembalikan `max(0, x)`. Tiruannya:

```python
def relu(x: torch.Tensor) -> torch.Tensor:
    return torch.maximum(torch.tensor(0), x)  # input harus berupa tensor

plt.plot(relu(A));
```

![Grafik hasil plot](../assets/images/output-fungsi-aktivasi-2.png)

Hasil plotnya sama dengan `torch.relu(A)`: semua nilai negatif menjadi nol, nilai positif tetap.

### Mengapa ReLU populer?

Yang wajib adalah aktivasi **non-linear**, bukan harus ReLU. Pilihan lain misalnya sigmoid, tanh, dan GELU. ReLU sering
dipilih untuk hidden layer karena:

- hitungannya ringan, cukup `max(0, x)`,
- gradiennya tetap 1 untuk angka positif. Gradien sigmoid paling besar hanya 0,25, sehingga makin mengecil saat melewati
  banyak layer dan layer awal menjadi sulit dilatih.

Kelemahannya, neuron yang selalu menghasilkan angka negatif akan terus mengeluarkan 0 dan bisa berhenti belajar.

Peran ReLU pada gambar dan feature map dibahas di [Apa itu CNN](../pytorch-computer-vision/cnn.md).

## Sigmoid

Rumus sigmoid: `1 / (1 + exp(-x))`.

```python
def sigmoid(x):
    return 1 / (1 + torch.exp(-x))

plt.plot(torch.sigmoid(A))  # versi PyTorch
plt.plot(sigmoid(A));       # versi kita
```

![Grafik hasil plot](../assets/images/output-fungsi-aktivasi-3.png)

Dua kurva itu berimpit: kita berhasil meniru `torch.sigmoid`.

## Kesimpulan

Dengan ini kita sudah meniru layer linear dan ReLU, jadi sebenarnya model kita bisa dibangun dari nol. Tetapi memakai
layer PyTorch jauh lebih mudah. Kita menyusun jaringan seperti **bata Lego**. Layer bawaan sudah diuji
terhadap error, dihitung secepat mungkin di balik layar, dan memanfaatkan GPU.

Yang dilakukan model saat belajar: menyesuaikan nilai-nilai parameter untuk menurunkan loss dan menaikkan akurasi, dengan
menggabungkan layer linear dan fungsi non-linear. Prinsip ini sama pada dataset kecil maupun model sangat besar.

Berikutnya: masalah **multiclass**.

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan.

```python
import torch

import matplotlib.pyplot as plt

A = torch.arange(-10, 10, 1, dtype=torch.float32)
A.dtype

plt.plot(A);
plt.show()

def relu(x: torch.Tensor) -> torch.Tensor:
    return torch.maximum(torch.tensor(0), x)  # input harus berupa tensor

plt.plot(relu(A));
plt.show()

def sigmoid(x):
    return 1 / (1 + torch.exp(-x))

plt.plot(torch.sigmoid(A))  # versi PyTorch
plt.plot(sigmoid(A));       # versi kita
plt.show()
```

## Ringkasan

- Fungsi aktivasi dipasang di antara layer untuk menambah non-linearitas. Tanpa itu, tumpukan layer linear setara dengan satu layer linear dan hanya bisa membuat garis lurus.
- ReLU = `max(0, x)`, sigmoid = `1 / (1 + exp(-x))`; keduanya mudah ditiru dengan operasi tensor.
- Jaringan saraf adalah tumpukan fungsi linear dan non-linear.
- Layer bawaan PyTorch lebih cepat, teruji, dan mendukung GPU.
