# Loss dan Optimizer V1

## Learning objectives

- Menyiapkan loss function, optimizer, dan metrik untuk `model_1`.
- Memahami praktik mengubah satu hal per eksperimen.
- Mengulang peran loss function dan optimizer.

Kita sudah membuat model baru. Sekarang kita siapkan loss function, optimizer, dan metrik evaluasinya. Ini sama persis dengan
`model_0`, jadi tidak perlu penjelasan panjang.

```python
from helper_functions import accuracy_fn

# Loss function untuk klasifikasi multiclass
loss_fn = nn.CrossEntropyLoss()

# Optimizer: parameternya dari model_1
optimizer = torch.optim.SGD(params=model_1.parameters(),
                            lr=0.1)
```

- Loss function: `nn.CrossEntropyLoss`, karena ini klasifikasi multiclass.
- Optimizer: `torch.optim.SGD` dengan `params=model_1.parameters()` dan learning rate yang **sama** seperti model sebelumnya.
- Metrik: `accuracy_fn` dari `helper_functions.py`, karena akurasi salah satu metrik klasifikasi dasar.

!!! tip "Ubah satu hal per eksperimen"
    Jika kamu menjalankan beberapa eksperimen, sebaiknya hanya mengubah satu atau beberapa hal saja per eksperimen, agar kamu tahu
    apa yang sebenarnya memengaruhi model, baik membuatnya lebih baik maupun tidak. Di sini kita hanya mengubah modelnya (menambahkan
    ReLU) dan memindahkannya ke GPU.

Kuis singkat:

- **Loss function** mengukur seberapa salah model.
- **Optimizer** memperbarui parameter model untuk mengurangi loss.
- **Fungsi akurasi** mengukur akurasi model.

Berikutnya kita butuh training loop. Kita sudah menghabiskan banyak waktu menulisnya, dan saat membuat `eval_model` kita
memperlihatkan manfaat menjadikan kode sebagai fungsi. Maka, loop training dan testing pun akan dibungkus fungsi: `train_step`
dan `test_step`. Keduanya butuh parameter; coba pikirkan apa saja, lalu kita kerjakan bersama.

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

# Loss function untuk klasifikasi multiclass
loss_fn = nn.CrossEntropyLoss()

# Optimizer: parameternya dari model_1
optimizer = torch.optim.SGD(params=model_1.parameters(),
                            lr=0.1)
```

## Ringkasan

- `model_1` memakai loss, optimizer, dan learning rate yang sama dengan `model_0`.
- Ubah sedikit hal per eksperimen agar sebab-akibat jelas.
- Langkah berikut: membungkus training dan testing loop menjadi fungsi.
