# Model V1

## Learning objectives

- Membuat model dengan layer non-linear (ReLU) di antara layer linear.
- Menjalankan model di GPU lewat kode device agnostic.
- Memahami bahwa eksperimen perlu dicoba, bukan ditebak.

Kita sampai pada tahap "perbaiki lewat eksperimen". Sering kali itu berarti membangun model yang berbeda, memakai lebih banyak
data, atau mengubah banyak hal. Kita membangun **Model V1**: model yang lebih baik dengan **non-linearitas**.

## Non-linearitas

Di bab sebelumnya kita belajar bahwa non-linearitas membantu memodelkan data non-linear (data lingkaran tidak bisa dimodelkan
dengan garis lurus). Lewat gabungan fungsi linear dan non-linear, jaringan saraf bisa memodelkan hampir semua jenis data.

Tetapi, model hanya dengan layer linear (baseline kita) sudah bekerja cukup baik pada data pakaian ini. Gambar tas, misalnya,
tampak seperti garis-garis lurus. Namun ada juga bagian yang mungkin non-linear. Sulit menebaknya, dan di situlah eksperimen berperan:
terkadang kita tidak tahu apakah sebuah model akan bekerja di datamu, jadi kita coba berbagai hal.

Model V1 mirip V0, hanya ditambah dua layer **ReLU** setelah tiap layer linear. ReLU mengubah nilai negatif menjadi nol dan
membiarkan nilai positif.

![Model V1 sama dengan Model V0, ditambah ReLU setelah tiap layer linear](../assets/images/fashion-mnist-model-v1.svg)

Jika digambar sebagai jaringan neuron, bentuknya seperti ini:

![Jaringan neuron Model V1: 784 piksel, 10 neuron, ReLU, 10 neuron, ReLU, lalu 10 kelas](../assets/images/fashion-mnist-model-v1-neuron.svg)

- **Garis abu-abu** adalah bobot yang dilatih. Setiap neuron di layer linear terhubung ke semua nilai sebelumnya.
- **Garis oranye** menuju ReLU hanya satu untuk tiap neuron dan tidak punya bobot.
- Di akhir ada 10 keluaran, satu untuk tiap kelas pakaian.

Jika diurai, inilah yang terjadi pada satu gambar sepatu ketika melewati Model V1:

![Satu gambar diurai melewati Flatten, Linear, ReLU, Linear, dan ReLU sampai menjadi prediksi Ankle boot](../assets/images/fashion-mnist-model-v1-langkah.svg)

Ikuti warna kotak angkanya: **merah** adalah nilai negatif, dan setelah melewati ReLU nilai itu menjadi 0 (**abu-abu**). Nilai **hijau**
tidak berubah.

ReLU bekerja seperti penyaring. Setiap nilai diperiksa satu per satu (angka di gambar hanya contoh):

![ReLU mengubah nilai negatif menjadi 0 dan membiarkan nilai positif](../assets/images/fashion-mnist-relu.svg)

- Jumlah nilai yang masuk dan keluar sama, jadi ReLU tidak mengubah bentuk data.
- ReLU tidak punya bobot yang dilatih, jadi jumlah parameter V1 sama dengan V0: 7.960.
- Karena layer terakhir V1 juga ReLU, skor keluarannya tidak pernah negatif.

??? note "Apa itu layer Linear?"

    Layer linear menghitung **jumlah berbobot**: setiap nilai masuk dikalikan dengan bobotnya, semuanya dijumlahkan, lalu ditambah bias.

    ```text
    hasil = (x1 × w1) + (x2 × w2) + ... + bias
    ```

    Contoh satu neuron dengan tiga piksel (angkanya hanya contoh):

    | Piksel | Bobot | Hasil kali |
    | --- | --- | --- |
    | 0,5 | 2 | 1,0 |
    | 1,0 | -1 | -1,0 |
    | 0,2 | 3 | 0,6 |

    Jumlahnya 0,6. Jika biasnya 0,1, keluaran neuron itu **0,7**.

    Bobot menunjukkan seberapa besar pengaruh sebuah piksel bagi neuron itu. Bobot positif menaikkan hasil, bobot negatif menurunkannya,
    dan bobot yang mendekati 0 membuat pikselnya hampir diabaikan. Bobot dan bias inilah yang diperbarui `optimizer.step()` saat training.

    Model V1 punya dua layer linear:

    1. `nn.Linear(784, 10)`: 10 neuron, masing-masing melihat semua 784 piksel dan menghasilkan satu nilai.
    2. `nn.Linear(10, 10)`: 10 nilai itu diolah menjadi 10 skor, satu untuk tiap kelas pakaian.

    !!! note "Mengapa disebut linear, dan mengapa perlu ReLU?"
        Perhitungannya hanya perkalian dan penjumlahan. Untuk satu input, rumusnya `y = w × x + b`, dan grafiknya garis lurus.

        Dua layer linear yang ditumpuk langsung tetap setara dengan satu layer linear, jadi hanya bisa membentuk pola lurus. ReLU di
        antara keduanya membuat model bisa mempelajari pola yang berbelok.

## Kodenya

```python
class FashionMNISTModelV1(nn.Module):
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()
        self.layer_stack = nn.Sequential(
            nn.Flatten(),  # ratakan input menjadi satu vektor
            nn.Linear(in_features=input_shape, out_features=hidden_units),
            nn.ReLU(),     # fungsi non-linear
            nn.Linear(in_features=hidden_units, out_features=output_shape),
            nn.ReLU()      # fungsi non-linear
        )

    def forward(self, x: torch.Tensor):
        return self.layer_stack(x)
```

- Kelas dengan parameter sefleksibel fungsi: bila kamu membutuhkan variasi, bangun saja ke dalam kelasnya.
- `nn.Flatten()` harus ada agar bentuknya benar (tanpanya terjadi error bentuk).
- `out_features` layer linear pertama adalah `hidden_units`, karena harus sama dengan `in_features` layer berikutnya.
- `nn.ReLU()` tidak mengubah bentuk data. Kamu bisa mengujinya dengan mencetak bentuknya.
- Biasanya layer linear diikuti fungsi non-linear, tetapi jaringan saraf bisa dikustomisasi sesuka hati; apakah hasilnya baik atau
  tidak, itu pertanyaan lain. Ini sebenarnya jaringan sebelumnya yang ditambah dua ReLU (kamu bisa mencoba dengan satu saja).

## Membuat instance di GPU

```python
torch.manual_seed(42)
model_1 = FashionMNISTModelV1(input_shape=784,                  # keluaran Flatten (28 * 28)
                              hidden_units=10,                  # sama seperti model sebelumnya
                              output_shape=len(class_names)     # satu neuron per kelas
                              ).to(device)                      # kirim ke device target

model_1
```

```text title="Output"
FashionMNISTModelV1(
  (layer_stack): Sequential(
    (0): Flatten(start_dim=1, end_dim=-1)
    (1): Linear(in_features=784, out_features=10, bias=True)
    (2): ReLU()
    (3): Linear(in_features=10, out_features=10, bias=True)
    (4): ReLU()
  )
)
```

`manual_seed` dipakai agar angkanya mendekati angkamu, karena instance baru dimulai dari angka acak. Dengan kode device
agnostic, kita cukup menulis `.to(device)`, tanpa menulis CPU secara tetap.

Periksa tempat model berada:

```python
next(model_1.parameters()).device
```

Jika GPU aktif, hasilnya perangkat `cuda` dengan indeks 0, yaitu GPU pertama yang tersedia.

Sekarang `model_1` sudah dibuat. Berikutnya: loss function dan optimizer. Petunjuknya, keduanya bisa sama persis dengan `model_0`.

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

# Kode device agnostic
device = "cuda" if torch.cuda.is_available() else "cpu"
device

class FashionMNISTModelV1(nn.Module):
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()
        self.layer_stack = nn.Sequential(
            nn.Flatten(),  # ratakan input menjadi satu vektor
            nn.Linear(in_features=input_shape, out_features=hidden_units),
            nn.ReLU(),     # fungsi non-linear
            nn.Linear(in_features=hidden_units, out_features=output_shape),
            nn.ReLU()      # fungsi non-linear
        )

    def forward(self, x: torch.Tensor):
        return self.layer_stack(x)

torch.manual_seed(42)
model_1 = FashionMNISTModelV1(input_shape=784,                  # keluaran Flatten (28 * 28)
                              hidden_units=10,                  # sama seperti model sebelumnya
                              output_shape=len(class_names)     # satu neuron per kelas
                              ).to(device)                      # kirim ke device target

model_1

next(model_1.parameters()).device
```

## Ringkasan

- `FashionMNISTModelV1` = `FashionMNISTModelV0` + dua `nn.ReLU()`.
- Mana yang lebih baik tidak bisa ditebak dari awal, jadi lakukan eksperimen.
- `.to(device)` memindahkan model ke GPU jika tersedia.
