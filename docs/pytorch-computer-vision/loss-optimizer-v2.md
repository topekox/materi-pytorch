# Loss dan Optimizer V2

## Learning objectives

- Menyiapkan loss function, metrik, dan optimizer untuk `model_2`.
- Mengingat posisi langkah ini dalam alur kerja PyTorch.

Posisi kita di alur kerja: data siap, model dibangun dan sudah kita telusuri. Selanjutnya **memilih loss function dan optimizer**, lalu melatih
CNN. Kita belum tahu apakah ia berhasil pada dataset kita (FashionMNIST), jadi kita harus mencobanya.

```python
from helper_functions import accuracy_fn

# Loss function / metrik evaluasi / optimizer
loss_fn = nn.CrossEntropyLoss()  # klasifikasi multiclass
optimizer = torch.optim.SGD(params=model_2.parameters(),
                            lr=0.1)
```

- `accuracy_fn` sudah pernah diimpor, tetapi kita impor lagi agar lengkap.
- `nn.CrossEntropyLoss` karena masalahnya klasifikasi multiclass.
- `torch.optim.SGD` dengan parameter dari `model_2.parameters()` dan learning rate `0.1`, sama seperti model sebelumnya.

Untuk mengingat apa yang dioptimalkan: `model_2.state_dict()` berisi banyak bobot dan bias acak (misalnya dari layer konvolusi dan layer linear).
Parameter inilah yang kita optimalkan agar bisa memprediksi dataset FashionMNIST.

Tantangan: pakai `train_step` dan `test_step` untuk melatih `model_2`. Kita kerjakan bersama di sub-bab berikutnya.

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

class FashionMNISTModelV2(nn.Module):
    """Arsitektur model yang mereplikasi TinyVGG dari situs CNN Explainer."""
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()

        # Blok konvolusi 1
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(in_channels=input_shape,
                      out_channels=hidden_units,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_units,
                      out_channels=hidden_units,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        # Blok konvolusi 2
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(hidden_units, hidden_units, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_units, hidden_units, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # Layer classifier (output)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=hidden_units * 7 * 7,  # keluaran blok 2: 10 x 7 x 7
                      out_features=output_shape)
        )

    def forward(self, x):
        x = self.conv_block_1(x)
        x = self.conv_block_2(x)
        x = self.classifier(x)
        return x

torch.manual_seed(42)
model_2 = FashionMNISTModelV2(input_shape=1,     # jumlah color channel gambar kita (grayscale = 1)
                              hidden_units=10,   # sama seperti TinyVGG
                              output_shape=len(class_names)).to(device)

# Loss function / metrik evaluasi / optimizer
loss_fn = nn.CrossEntropyLoss()  # klasifikasi multiclass
optimizer = torch.optim.SGD(params=model_2.parameters(),
                            lr=0.1)
```

## Ringkasan

- `model_2` memakai `CrossEntropyLoss`, `SGD` (lr 0,1), dan `accuracy_fn`, sama seperti model sebelumnya.
- Fungsi `train_step` dan `test_step` siap dipakai untuk melatihnya.
