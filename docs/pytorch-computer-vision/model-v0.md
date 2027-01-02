# Model V0

## Learning objectives

- Memahami mengapa kita membuat Model V0 yang sederhana lebih dulu.
- Membangun model baseline `FashionMNISTModelV0` dengan `nn.Flatten` dan dua layer linear.
- Menyelaraskan `input_shape`, `hidden_units`, dan `output_shape`.
- Menguji bentuk model dengan *dummy forward pass*.

## Mengapa membuat Model V0 dulu?

Untuk gambar, CNN biasanya lebih cocok daripada layer linear. Lalu mengapa tidak langsung membuat CNN? Karena tanpa pembanding,
kita tidak bisa menilai apakah model yang rumit itu memang lebih baik. **V0** berarti versi nol: titik awal yang akan
diperbaiki oleh V1 dan V2.

Ibarat mencoba cara belajar baru, kamu perlu tahu nilai ujianmu **sebelum** memakai cara itu. Tanpa nilai awal, nilai 85 tidak
memberi tahu apakah cara barunya berhasil. Model V0 adalah nilai awal tersebut.

Alasan memulai dari model sederhana:

1. **Menjadi pembanding.** Setiap model berikutnya diukur terhadap V0. Jika hasilnya tidak lebih baik, tambahan kerumitannya belum
   terbayar.
2. **Memeriksa seluruh alur kerja.** Data, `DataLoader`, bentuk tensor, loss, dan training loop diuji bersama model yang kecil.
   Jika ada error, tempat yang perlu dicari lebih sedikit.
3. **Cepat dilatih.** Modelnya kecil, sehingga kita bisa segera melihat hasil dan memperbaiki kesalahan, bahkan di CPU.
4. **Mengetahui apakah masalahnya butuh model rumit.** Kadang model sederhana sudah cukup, dan model yang lebih besar hanya menambah
   waktu training serta risiko *overfitting*.

Di bab ini, ada tiga model yang dibangun bertahap:

| Model | Isi | Pertanyaan yang dijawab |
| --- | --- | --- |
| **V0** (halaman ini) | Flatten + dua layer linear | Seberapa jauh model paling sederhana bisa bekerja? |
| [**V1**](model-v1.md) | V0 + ReLU | Apakah non-linearitas membantu? |
| [**V2**](model-v2.md) | CNN (TinyVGG) | Apakah layer yang dirancang untuk gambar lebih baik? |

Dari satu versi ke versi berikutnya, data dan cara mengukurnya tetap sama. Karena itu hasilnya bisa dibandingkan secara adil di
sub-bab [Membandingkan Model](bandingkan-model.md).

!!! note "V0 tidak harus bagus"
    Tugas V0 bukan menjadi model terbaik, melainkan memberi angka awal. Sebagai patokan, FashionMNIST punya 10 kelas dengan jumlah
    gambar yang sama, jadi menebak asal hanya benar sekitar 10%. V0 setidaknya harus jauh di atas angka itu.

## Kelas modelnya

```python
from torch import nn

class FashionMNISTModelV0(nn.Module):
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()
        self.layer_stack = nn.Sequential(
            nn.Flatten(),  # ratakan gambar menjadi satu vektor
            nn.Linear(in_features=input_shape, out_features=hidden_units),
            nn.Linear(in_features=hidden_units, out_features=output_shape)
        )

    def forward(self, x):
        return self.layer_stack(x)
```

Penjelasan:

- Konstruktor menerima `input_shape`, `hidden_units`, dan `output_shape` (dengan *type hint* bilangan bulat). Bentuk input
  dan output sangat penting bagi model machine learning.
- `nn.Sequential` meneruskan data layer demi layer. Layer pertama `nn.Flatten()` meratakan dimensi gambar. Lalu dua layer
  `nn.Linear`.
- `out_features` layer pertama (`hidden_units`) harus sama dengan `in_features` layer berikutnya, karena input suatu layer harus
  cocok dengan output layer sebelumnya.
- Setiap subclass `nn.Module` harus menimpa `forward`. Di sini `forward` hanya mengembalikan `self.layer_stack(x)`: input
  (satu batch) dilewatkan ke flatten, lalu linear pertama, lalu linear kedua.
- Flatten tidak punya parameter yang bisa dipelajari. Hanya dua layer linear. Dan **tidak ada non-linearitas**. Apakah ini akan
  cukup? Kita lihat setelah model dilatih.

### Peran Flatten di Model V0

Ilustrasi berikut mengikuti satu gambar sepatu bot (`train_data[0]`) dari awal sampai akhir model:

![Gambar 28 x 28 diratakan nn.Flatten menjadi 784 nilai, lalu masuk ke dua layer linear sampai menjadi 10 logit](../assets/images/model-v0-flatten.svg)

- **Flatten** menyambung 28 baris piksel menjadi 784 nilai. Setiap nilai menjadi satu input bagi layer linear pertama, karena itu
  `in_features=784`.
- **Layer linear pertama** menghubungkan ke-784 nilai itu dengan 10 hidden unit: 784 × 10 bobot + 10 bias = 7.850 parameter.
- **Layer linear kedua** menghasilkan 10 logit, satu per kelas: 10 × 10 bobot + 10 bias = 110 parameter.

Cara Flatten menyusun ulang piksel baris demi baris dijelaskan di sub-bab [Model Baseline dan Flatten](layer-flatten.md).

## Membuat instance

```python
torch.manual_seed(42)

# Buat model dengan parameter input
model_0 = FashionMNISTModelV0(
    input_shape=784,                 # 28 * 28
    hidden_units=10,                 # jumlah hidden unit
    output_shape=len(class_names)    # satu per kelas
).to("cpu")

model_0
```

```text title="Output"
FashionMNISTModelV0(
  (layer_stack): Sequential(
    (0): Flatten(start_dim=1, end_dim=-1)
    (1): Linear(in_features=784, out_features=10, bias=True)
    (2): Linear(in_features=10, out_features=10, bias=True)
  )
)
```

- `input_shape=784` karena output `Flatten` (28 × 28) menjadi input layer linear. Dokumentasi `nn.Linear` menyebutkan
  `in_features` adalah ukuran tiap sampel input.
- `output_shape=len(class_names)`: satu output per kelas (10).
- Model sengaja ditaruh di **CPU** dulu. Nanti kita bandingkan kecepatannya di CPU dan GPU.

## Dummy forward pass

Cara baik memeriksa apakah bentuk model benar adalah *dummy forward pass*:

```python
dummy_x = torch.rand([1, 1, 28, 28])  # satu batch, satu channel, 28 x 28
model_0(dummy_x).shape
```

```text title="Output"
torch.Size([1, 10])
```

Keluarannya sepuluh logit, **satu per kelas**, persis seperti yang kita mau.

### Apa jadinya tanpa Flatten?

Jika `nn.Flatten()` dihapus, error: dua bentuk tidak bisa dikalikan (`mat1 and mat2 shapes cannot be multiplied`).
Jika `input_shape` diubah menjadi 28, tidak ada error perkalian tetapi hasilnya `[1, 28, 10]`, yaitu 28 sampel berisi
sepuluh nilai, bukan yang kita mau. Kita ingin memadatkan gambar menjadi **satu vektor**, itulah gunanya flatten.

Kesalahan ketidakcocokan bentuk tensor adalah salah satu kesalahan terbesar di machine learning. Awalnya agak rumit, tetapi
menyenangkan setelah berhasil. Ingat data yang kamu pakai, dan periksa dokumentasi tentang bentuk input yang diharapkan
suatu layer.

## Isi model

```python
model_0.state_dict()
```

```text title="Output"
OrderedDict([('layer_stack.1.weight',
              tensor([[ 0.0273,  0.0296, -0.0084,  ..., -0.0142,  0.0093,  0.0135],
                      [-0.0188, -0.0354,  0.0187,  ..., -0.0106, -0.0001,  0.0115],
                      [-0.0008,  0.0017,  0.0045,  ..., -0.0127, -0.0188,  0.0059],
                      ...,
                      [-0.0116,  0.0273, -0.0344,  ...,  0.0176,  0.0283, -0.0011],
                      [-0.0230,  0.0257,  0.0291,  ..., -0.0187, -0.0087,  0.0001],
                      [ 0.0176, -0.0147,  0.0053,  ..., -0.0336, -0.0221,  0.0205]])),
             ('layer_stack.1.bias',
              tensor([-0.0093,  0.0283, -0.0033,  0.0255,  0.0017,  0.0037, -0.0302, -0.0123,
                       0.0018,  0.0163])),
             ('layer_stack.2.weight',
              tensor([[ 0.0614, -0.0687,  0.0021,  0.2718,  0.2109,  0.1079, -0.2279, -0.1063,
                        0.2019,  0.2847],
                      [-0.1495,  0.1344, -0.0740,  0.2006, -0.0475, -0.2514, -0.3130, -0.0118,
                        0.0932, -0.1864],
                      [ 0.2488,  0.1500,  0.1907,  0.1457, -0.3050, -0.0580,  0.1643,  0.1565,
                       -0.2877, -0.1792],
                      [ 0.2305, -0.2618,  0.2397, -0.0610,  0.0232,  0.1542,  0.0851, -0.2027,
                        0.1030, -0.2715],
                      [-0.1596, -0.0555, -0.0633,  0.2302, -0.1726,  0.2654,  0.1473,  0.1029,
                        0.2252, -0.2160],
                      [-0.2725,  0.0118,  0.1559,  0.1596,  0.0132,  0.3024,  0.1124,  0.1366,
                       -0.1533,  0.0965],
                      [-0.1184, -0.2555, -0.2057, -0.1909, -0.0477, -0.1324,  0.2905,  0.1307,
                       -0.2629,  0.0133],
                      [ 0.2727, -0.0127,  0.0513,  0.0863, -0.1043, -0.2047, -0.1185, -0.0825,
                        0.2488, -0.2571],
                      [ 0.0425, -0.1209, -0.0336, -0.0281, -0.1227,  0.0730,  0.0747, -0.1816,
                        0.1943,  0.2853],
                      [-0.1310,  0.0645, -0.1171,  0.2168, -0.0245, -0.2820,  0.0736,  0.2621,
                        0.0012, -0.0810]])),
             ('layer_stack.2.bias',
              tensor([-0.0087,  0.1791,  0.2712, -0.0791,  0.1685,  0.1762,  0.2825,  0.2266,
                      -0.2612, -0.2613]))])
```

Tanda `...` berarti PyTorch meringkas tampilannya, bukan ada nilai yang hilang. Cara membacanya:

| Nama | Bentuk | Artinya |
| --- | --- | --- |
| `layer_stack.1.weight` | `[10, 784]` | 10 hidden unit, masing-masing punya 784 bobot (satu per piksel) |
| `layer_stack.1.bias` | `[10]` | satu bias per hidden unit |
| `layer_stack.2.weight` | `[10, 10]` | 10 kelas, masing-masing punya 10 bobot (satu per hidden unit) |
| `layer_stack.2.bias` | `[10]` | satu bias per kelas |

Penomorannya mulai dari `1` karena `layer_stack.0` adalah `nn.Flatten`, yang tidak punya parameter. Nilai di atas adalah nilai awal
**sebelum** training dengan `torch.manual_seed(42)`. Nilaimu bisa berbeda jika versi PyTorch atau urutan menjalankan selnya berbeda.

Hasilnya: layer pertama punya `weight` dan `bias`, dan layer kedua juga punya `weight` dan `bias`. Nilainya awalnya acak.
Inti deep learning adalah melewatkan data ke model dan memakai optimizer untuk memperbarui nilai-nilai acak itu agar lebih
baik mewakili **fitur** data. Fitur bisa berupa apa saja, misalnya pada gambar tas: pegangan melengkung di atas, ada sisi di
kiri dan kanan. Kita **tidak** memberi tahu model fitur apa yang harus dipelajari. Keajaiban machine learning adalah model
menemukannya sendiri, dan bobot serta bias itulah yang mewakili fitur-fitur di gambar kita.

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan.

```python
import torch
from torch import nn
from torchvision import datasets
from torchvision.transforms import ToTensor

# Data latih
train_data = datasets.FashionMNIST(
    root="data",             # tujuan unduhan
    train=True,              # data latih
    download=True,           # unduh jika belum ada
    transform=ToTensor(),    # ubah gambar menjadi tensor
    target_transform=None    # label dibiarkan apa adanya
)

# Data uji
test_data = datasets.FashionMNIST(
    root="data",
    train=False,             # data uji
    download=True,
    transform=ToTensor(),
    target_transform=None
)

class_names = train_data.classes

class FashionMNISTModelV0(nn.Module):
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()
        self.layer_stack = nn.Sequential(
            nn.Flatten(),  # ratakan gambar menjadi satu vektor
            nn.Linear(in_features=input_shape, out_features=hidden_units),
            nn.Linear(in_features=hidden_units, out_features=output_shape)
        )

    def forward(self, x):
        return self.layer_stack(x)

torch.manual_seed(42)

# Buat model dengan parameter input
model_0 = FashionMNISTModelV0(
    input_shape=784,                 # 28 * 28
    hidden_units=10,                 # jumlah hidden unit
    output_shape=len(class_names)    # satu per kelas
).to("cpu")

model_0

dummy_x = torch.rand([1, 1, 28, 28])  # satu batch, satu channel, 28 x 28
model_0(dummy_x).shape

model_0.state_dict()
```

## Ringkasan

- Model V0 dibuat lebih dulu sebagai pembanding, sekaligus untuk memeriksa alur kerja dengan model yang kecil dan cepat.
- `FashionMNISTModelV0` = `nn.Flatten` + dua `nn.Linear`, tanpa non-linearitas.
- `input_shape=784`, `hidden_units=10`, `output_shape=10` (jumlah kelas).
- Dummy forward pass memeriksa bentuk model: hasilnya `[1, 10]`.
- Ketidakcocokan bentuk adalah error yang sangat umum, jadi periksa bentuk input yang diharapkan tiap layer.
