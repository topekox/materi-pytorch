# Fungsi Test Step

## Learning objectives

- Membungkus testing loop menjadi fungsi `test_step`.
- Memahami mengapa `test_step` tidak butuh optimizer.
- Memahami bahwa penyesuaian metrik harus tetap di dalam context manager `inference_mode`.

Setelah `train_step`, kita lakukan hal yang sama untuk loop testing.

## Parameternya

Sama seperti `train_step`, tetapi **tanpa optimizer**, karena saat testing kita tidak mengoptimalkan apa pun, hanya mengevaluasi.

| Parameter | Keterangan |
| --- | --- |
| `model` | `torch.nn.Module` yang dievaluasi |
| `data_loader` | `DataLoader` data uji |
| `loss_fn` | Loss function |
| `accuracy_fn` | Fungsi akurasi |
| `device` | Perangkat target (bawaan: `device` yang sudah diatur) |

## Kodenya

```python
def test_step(model: torch.nn.Module,
              data_loader: torch.utils.data.DataLoader,
              loss_fn: torch.nn.Module,
              accuracy_fn,
              device: torch.device = device):
    """Melakukan satu langkah testing: model mengevaluasi data_loader."""
    test_loss, test_acc = 0, 0

    # Mode evaluasi
    model.eval()

    # Inference mode: matikan pelacakan gradien
    with torch.inference_mode():
        for X, y in data_loader:
            # Pindahkan data ke device target
            X, y = X.to(device), y.to(device)

            # 1. Forward pass (keluaran berupa logit)
            test_pred = model(X)

            # 2. Akumulasikan loss dan akurasi per batch
            test_loss += loss_fn(test_pred, y)
            test_acc += accuracy_fn(y_true=y,
                                    y_pred=test_pred.argmax(dim=1))  # logit -> label

        # Rata-ratakan loss dan akurasi per batch
        test_loss /= len(data_loader)
        test_acc /= len(data_loader)

        # Cetak hasil
        print(f"Test loss: {test_loss:.5f} | Test acc: {test_acc:.2f}%\n")
```

Beberapa hal penting:

- Saat membuat prediksi (**inference**), letakkan model dalam `eval()` dan lakukan prediksi di dalam `inference_mode()` untuk
  mendapat percepatan sebanyak mungkin.
- Di dalam fungsi, kita cukup menulis `for X, y in data_loader`, tanpa harus menamainya `X_test` dan `y_test`.
- Data dipindahkan ke device target agar kode device agnostic, sama seperti model.
- Keluaran model adalah **logit**, jadi `argmax(dim=1)` mengubahnya menjadi label prediksi.
- Perhatikan penyesuaian rata-rata dan pencetakan hasil: itu berada **di luar loop batch tetapi masih di dalam context manager**.
  Ini penting. Jika kamu mengubah nilai yang dibuat di dalam context manager, lakukan di konteks itu juga, jika tidak PyTorch
  bisa memunculkan error. Silakan coba tulis di luarnya dan lihat hasilnya.
- Bila ingin akurasi dalam format persen yang lebih utuh, kamu bisa mengalikannya dengan 100. Jumlah desimal bebas.

## Memakainya

Panggil `train_step` untuk melatih, lalu `test_step` untuk mengevaluasi:

```python
train_step(model=model_1,
           data_loader=train_dataloader,
           loss_fn=loss_fn,
           optimizer=optimizer,
           accuracy_fn=accuracy_fn,
           device=device)

test_step(model=model_1,
          data_loader=test_dataloader,
          loss_fn=loss_fn,
          accuracy_fn=accuracy_fn,
          device=device)
```

Contoh hasil saat dijalankan di Google Colab dengan GPU T4:

```text title="Output"
Train loss: 1.05878 | Train acc: 62.19%
Test loss: 0.99506 | Test acc: 64.13%
```

- Baris pertama dicetak oleh `train_step`, baris kedua oleh `test_step`.
- Akurasi uji 64,13% berarti dari 100 gambar yang belum pernah dilihat model, sekitar 64 diprediksi benar.
- Akurasi latih dan uji berdekatan, jadi di sini tidak terlihat tanda overfitting.
- Nilaimu bisa berbeda, dan akan berubah jika `train_step` dijalankan lagi karena model melanjutkan belajar.

## Menyatukan keduanya

Dengan dua fungsi ini, loop optimisasi kita menjadi sangat ringkas: untuk setiap epoch, panggil `train_step`, lalu `test_step`,
dengan parameter yang sesuai. Fungsi-fungsi seperti ini bisa disimpan di file seperti `helper_functions.py` lalu diimpor, sehingga
kita tidak menulis ulang training loop. Contohnya akan kita lihat nanti. Sub-bab berikutnya memakainya untuk melatih `model_1`.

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

def test_step(model: torch.nn.Module,
              data_loader: torch.utils.data.DataLoader,
              loss_fn: torch.nn.Module,
              accuracy_fn,
              device: torch.device = device):
    """Melakukan satu langkah testing: model mengevaluasi data_loader."""
    test_loss, test_acc = 0, 0

    # Mode evaluasi
    model.eval()

    # Inference mode: matikan pelacakan gradien
    with torch.inference_mode():
        for X, y in data_loader:
            # Pindahkan data ke device target
            X, y = X.to(device), y.to(device)

            # 1. Forward pass (keluaran berupa logit)
            test_pred = model(X)

            # 2. Akumulasikan loss dan akurasi per batch
            test_loss += loss_fn(test_pred, y)
            test_acc += accuracy_fn(y_true=y,
                                    y_pred=test_pred.argmax(dim=1))  # logit -> label

        # Rata-ratakan loss dan akurasi per batch
        test_loss /= len(data_loader)
        test_acc /= len(data_loader)

        # Cetak hasil
        print(f"Test loss: {test_loss:.5f} | Test acc: {test_acc:.2f}%\n")

# Coba untuk satu epoch
train_step(model=model_1,
           data_loader=train_dataloader,
           loss_fn=loss_fn,
           optimizer=optimizer,
           accuracy_fn=accuracy_fn,
           device=device)

test_step(model=model_1,
          data_loader=test_dataloader,
          loss_fn=loss_fn,
          accuracy_fn=accuracy_fn,
          device=device)
```

## Ringkasan

- `test_step` mirip `train_step`, tetapi tanpa optimizer dan tanpa langkah backpropagation.
- Gunakan `model.eval()` dan `torch.inference_mode()` untuk prediksi.
- Penyesuaian metrik harus tetap di dalam context manager `inference_mode`.
