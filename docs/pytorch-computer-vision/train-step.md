# Fungsi Train Step

## Learning objectives

- Membungkus training loop menjadi fungsi `train_step`.
- Menentukan parameter fungsi (model, data loader, loss, optimizer, akurasi, device).
- Memahami mengapa fungsi mengurangi risiko kesalahan.

Kita sudah menulis kode training dan evaluasi berkali-kali. Kini kita bungkus menjadi fungsi. Selain praktik yang baik, ini
mengurangi kesalahan: jika kita sudah punya loop yang berfungsi untuk masalah kita, simpan sebagai fungsi dan panggil
berulang-ulang.

Kita membuat dua fungsi: **`train_step`** untuk satu langkah training dan **`test_step`** untuk satu langkah testing.
(Nama ini hanya pilihan; panggil sesukamu.) Lalu untuk setiap epoch kita tinggal memanggil keduanya.

## Parameternya

Apa saja yang dibutuhkan `train_step`?

| Parameter | Keterangan |
| --- | --- |
| `model` | `torch.nn.Module` yang akan dilatih |
| `data_loader` | `torch.utils.data.DataLoader` |
| `loss_fn` | Loss function |
| `optimizer` | `torch.optim.Optimizer` |
| `accuracy_fn` | Fungsi akurasi (nilai tambah) |
| `device` | Perangkat target, bawaannya `device` yang sudah diatur, agar kode device agnostic |

*Type hint* di atas bukan keharusan, tetapi relatif baru di Python dan makin sering muncul. Ia membantu orang memahami apa yang
diharapkan kode kita. Empat parameter pertama paling penting.

## Kodenya

```python
def train_step(model: torch.nn.Module,
               data_loader: torch.utils.data.DataLoader,
               loss_fn: torch.nn.Module,
               optimizer: torch.optim.Optimizer,
               accuracy_fn,
               device: torch.device = device):
    """Melakukan satu langkah training: model belajar dari data_loader."""
    train_loss, train_acc = 0, 0

    # Mode training (bawaan, tetapi dipanggil agar pasti)
    model.train()

    # Loop melalui batch
    for batch, (X, y) in enumerate(data_loader):
        # Pindahkan data ke device target
        X, y = X.to(device), y.to(device)

        # 1. Forward pass (keluaran berupa logit)
        y_pred = model(X)

        # 2. Hitung loss dan akurasi per batch
        loss = loss_fn(y_pred, y)
        train_loss += loss
        train_acc += accuracy_fn(y_true=y,
                                 y_pred=y_pred.argmax(dim=1))  # logit -> label

        # 3. Zero grad
        optimizer.zero_grad()

        # 4. Backpropagation
        loss.backward()

        # 5. Optimizer step
        optimizer.step()

    # Rata-ratakan loss dan akurasi per batch (di luar loop batch)
    train_loss /= len(data_loader)
    train_acc /= len(data_loader)
    print(f"Train loss: {train_loss:.5f} | Train acc: {train_acc:.2f}%")
```

Yang berubah dari loop sebelumnya:

- Tidak lagi memakai `model_0` secara tetap, agar fungsi ini bisa dipakai dengan **model apa pun**. `data_loader`, `loss_fn`,
  dan `optimizer` juga datang dari parameter.
- Data dipindahkan ke device target (`X.to(device)`, `y.to(device)`), agar kode device agnostic.
- Kita juga mengakumulasi **akurasi latih** per batch. Keluaran model adalah logit, jadi `argmax(dim=1)` mengubahnya menjadi label
  agar formatnya sama dengan label asli.
- Pencetakan per batch dihapus. Pencetakan dilakukan di **akhir langkah** (di luar loop batch), setelah rata-rata loss dan
  akurasi per batch dihitung.

Jika semuanya benar, `train_step` bisa dipanggil dengan model, data loader, loss, optimizer, fungsi akurasi, dan device, lalu
melakukan seluruh langkah itu otomatis.

## Memakainya

```python
train_step(model=model_1,
           data_loader=train_dataloader,
           loss_fn=loss_fn,
           optimizer=optimizer,
           accuracy_fn=accuracy_fn,
           device=device)
```

Contoh hasil saat dijalankan di Google Colab dengan GPU T4:

```text title="Output"
Train loss: 1.05878 | Train acc: 62.19%
```

- Satu kali pemanggilan berarti model melihat seluruh data latih satu kali, yaitu satu epoch.
- `Train loss` dan `Train acc` adalah rata-rata dari semua batch latih.
- Nilaimu bisa berbeda. Jika sel ini dijalankan lagi, `model_1` **melanjutkan** belajar dari bobot terakhirnya, bukan mulai dari
  awal, jadi angkanya ikut berubah.

## Tantangan

Buat fungsi `test_step` dengan format yang sama, berdasarkan testing loop yang sudah ditulis sebelumnya. Kita bahas di
sub-bab berikutnya.

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan.

```python
import requests
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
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

# Hyperparameter batch size
BATCH_SIZE = 32

# Ubah dataset menjadi iterable (batch)
train_dataloader = DataLoader(dataset=train_data,
                              batch_size=BATCH_SIZE,
                              shuffle=True)

test_dataloader = DataLoader(dataset=test_data,
                             batch_size=BATCH_SIZE,
                             shuffle=False)  # data uji tidak diacak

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

def train_step(model: torch.nn.Module,
               data_loader: torch.utils.data.DataLoader,
               loss_fn: torch.nn.Module,
               optimizer: torch.optim.Optimizer,
               accuracy_fn,
               device: torch.device = device):
    """Melakukan satu langkah training: model belajar dari data_loader."""
    train_loss, train_acc = 0, 0

    # Mode training (bawaan, tetapi dipanggil agar pasti)
    model.train()

    # Loop melalui batch
    for batch, (X, y) in enumerate(data_loader):
        # Pindahkan data ke device target
        X, y = X.to(device), y.to(device)

        # 1. Forward pass (keluaran berupa logit)
        y_pred = model(X)

        # 2. Hitung loss dan akurasi per batch
        loss = loss_fn(y_pred, y)
        train_loss += loss
        train_acc += accuracy_fn(y_true=y,
                                 y_pred=y_pred.argmax(dim=1))  # logit -> label

        # 3. Zero grad
        optimizer.zero_grad()

        # 4. Backpropagation
        loss.backward()

        # 5. Optimizer step
        optimizer.step()

    # Rata-ratakan loss dan akurasi per batch (di luar loop batch)
    train_loss /= len(data_loader)
    train_acc /= len(data_loader)
    print(f"Train loss: {train_loss:.5f} | Train acc: {train_acc:.2f}%")

# Coba untuk satu epoch
train_step(model=model_1,
           data_loader=train_dataloader,
           loss_fn=loss_fn,
           optimizer=optimizer,
           accuracy_fn=accuracy_fn,
           device=device)
```

## Ringkasan

- `train_step` membungkus training loop agar bisa dipakai ulang dengan model apa pun.
- Parameter utama: model, data loader, loss function, optimizer; opsional: fungsi akurasi dan device.
- Loss dan akurasi dihitung per batch, lalu dirata-ratakan dan dicetak di akhir langkah.
