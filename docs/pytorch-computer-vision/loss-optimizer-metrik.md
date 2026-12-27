# Loss, Optimizer, dan Metrik

## Learning objectives

- Memilih loss function, optimizer, dan metrik evaluasi untuk klasifikasi multiclass.
- Mengunduh `helper_functions.py` dan mengimpor fungsi akurasi.
- Memahami praktik memisahkan fungsi bantu ke file `.py`.

Kita sudah punya data dalam bentuk tensor dan model baseline. Langkah berikutnya di alur kerja: memilih loss function dan
optimizer.

## Pilihan

| Komponen | Pilihan | Alasan |
| --- | --- | --- |
| Loss function | `nn.CrossEntropyLoss()` | Data multiclass |
| Optimizer | `torch.optim.SGD` (*stochastic gradient descent*) | Optimizer tingkat dasar. Adam juga pilihan |
| Metrik evaluasi | **Akurasi** | Masalah klasifikasi |

Untuk akurasi, kita bisa memakai `torchmetrics` atau fungsi `accuracy_fn` yang sudah kita tulis di bab klasifikasi. Fungsi
itu juga sudah disimpan di `helper_functions.py`.

## Mengunduh `helper_functions.py`

Praktik yang umum pada proyek Python besar, terutama deep learning, adalah memisahkan fungsionalitas ke beberapa file Python
agar kode yang sama tidak ditulis ulang. Misalnya training dan testing loop yang sudah berhasil bisa disimpan ke file `.py` lalu
diimpor.

```python
import requests
from pathlib import Path

# Unduh helper functions jika belum ada
if Path("helper_functions.py").is_file():
    print("helper_functions.py already exists, skipping download...")
else:
    print("Downloading helper_functions.py")
    request = requests.get("https://raw.githubusercontent.com/mrdbourke/pytorch-deep-learning/main/helper_functions.py")
    with open("helper_functions.py", "wb") as f:
        f.write(request.content)
```

Penting: yang diunduh adalah URL **raw** dari file di GitHub. Di kode ini, Python membuat file `helper_functions.py` dengan
izin tulis biner, lalu menulis isi hasil unduhan ke dalamnya.

```python
# Impor fungsi akurasi
from helper_functions import accuracy_fn
```

Editor mungkin menampilkan peringatan bahwa impor tidak ditemukan, tetapi kodenya tetap berjalan. Isi `helper_functions.py`
bisa kamu sesuaikan dengan fungsi bantu yang kamu perlukan. (`accuracy_fn` punya *docstring* yang menjelaskan bahwa fungsi itu
menghitung akurasi antara label asli dan prediksi.)

## Membuat loss function dan optimizer

```python
# Loss function untuk multiclass
loss_fn = nn.CrossEntropyLoss()

# Optimizer: perbarui parameter model_0
optimizer = torch.optim.SGD(params=model_0.parameters(),
                            lr=0.1)
```

Parameter yang dioptimalkan adalah semua angka acak di `model_0`, agar lebih baik mewakili data. Learning rate 0,1 sengaja
tinggi karena dataset ini sederhana. Jika tidak berhasil, kita bisa menyesuaikannya lewat eksperimen.

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan.

```python
import requests
from pathlib import Path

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

# Unduh helper functions jika belum ada
if Path("helper_functions.py").is_file():
    print("helper_functions.py already exists, skipping download...")
else:
    print("Downloading helper_functions.py")
    request = requests.get("https://raw.githubusercontent.com/mrdbourke/pytorch-deep-learning/main/helper_functions.py")
    with open("helper_functions.py", "wb") as f:
        f.write(request.content)

# Impor fungsi akurasi
from helper_functions import accuracy_fn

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

# Loss function untuk multiclass
loss_fn = nn.CrossEntropyLoss()

# Optimizer: perbarui parameter model_0
optimizer = torch.optim.SGD(params=model_0.parameters(),
                            lr=0.1)
```

## Ringkasan

- Loss: `nn.CrossEntropyLoss`. Optimizer: `torch.optim.SGD` (`lr=0.1`). Metrik: akurasi.
- `helper_functions.py` diunduh dari URL raw GitHub, lalu `accuracy_fn` diimpor.
- Memisahkan fungsi bantu ke file `.py` membuat kode tidak perlu ditulis ulang.
