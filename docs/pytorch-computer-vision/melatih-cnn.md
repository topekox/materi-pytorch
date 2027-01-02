# Melatih CNN

## Learning objectives

- Melatih `model_2` (CNN) memakai `train_step` dan `test_step`.
- Mematikan pencetakan bentuk di `forward` sebelum training.
- Mendapatkan dictionary hasil `model_2` dan membandingkannya dengan baseline.

Berkat fungsi yang sudah dibuat, kita tidak perlu menulis ulang seluruh training loop dan testing loop.

![Setiap epoch menjalankan train_step dengan lima langkah untuk 1.875 batch, lalu test_step untuk 313 batch tanpa mengubah bobot](../assets/images/melatih-cnn.svg)

- **`train_step`** mengubah bobot CNN setelah setiap batch. Angka 1 sampai 5 menunjukkan urutan langkahnya.
- **`test_step`** hanya mengukur loss dan akurasi pada gambar yang tidak dipakai untuk belajar, jadi bobotnya tetap.
- Batch uji terakhir hanya berisi 16 gambar, karena 10.000 tidak habis dibagi 32. Itu sebabnya jumlahnya 313 batch.

## Kodenya

```python
torch.manual_seed(42)
torch.cuda.manual_seed(42)  # agar eksperimen di CUDA sereproduksibel mungkin

# Ukur waktu
train_time_start_model_2 = timer()

# Training dan testing, tiga epoch agar eksperimen singkat
epochs = 3
for epoch in tqdm(range(epochs)):
    print(f"Epoch: {epoch}\n---------")
    train_step(model=model_2,
               data_loader=train_dataloader,
               loss_fn=loss_fn,
               optimizer=optimizer,
               accuracy_fn=accuracy_fn,
               device=device)
    test_step(model=model_2,
              data_loader=test_dataloader,
              loss_fn=loss_fn,
              accuracy_fn=accuracy_fn,
              device=device)

train_time_end_model_2 = timer()
total_train_time_model_2 = print_train_time(start=train_time_start_model_2,
                                            end=train_time_end_model_2,
                                            device=device)
```

```text title="Output"
Epoch: 0
---------
Train loss: 0.59616 | Train acc: 78.29%
Test loss: 0.39675 | Test acc: 85.65%

Epoch: 1
---------
Train loss: 0.36415 | Train acc: 86.87%
Test loss: 0.35667 | Test acc: 86.63%

Epoch: 2
---------
Train loss: 0.32657 | Train acc: 88.14%
Test loss: 0.32354 | Test acc: 88.00%

Train time on cuda: 35.302125 seconds
```

Output ini berasal dari Google Colab dengan GPU T4. Angka dan waktunya bisa sedikit berbeda di perangkatmu.

Kita mengukur waktu karena model dibandingkan bukan hanya dari metrik evaluasi, tetapi juga dari lama training. Tidak ada gunanya
model yang sangat bagus tetapi butuh waktu sepuluh kali lebih lama (walau bergantung pada masalahnya). Umumnya model yang lebih baik butuh
waktu training lebih lama, meski tidak selalu.

!!! warning "Matikan pencetakan bentuk"
    Jika `print(x.shape)` di dalam `forward` belum dikomentari, setiap forward pass akan mencetak bentuk. Dengan ribuan batch, outputnya
    sangat banyak (di Colab, output dipotong menjadi sekitar 5000 baris terakhir) dan sel jadi lama berjalan. Hentikan sel,
    beri komentar pada baris `print`, jalankan ulang sel definisi model dan instance-nya, lalu jalankan training lagi.

## Hasil

Loss turun dan akurasi naik di setiap epoch:

| Epoch | Train loss | Train acc | Test loss | Test acc |
| --- | --- | --- | --- | --- |
| 0 | 0,59616 | 78,29% | 0,39675 | 85,65% |
| 1 | 0,36415 | 86,87% | 0,35667 | 86,63% |
| 2 | 0,32657 | 88,14% | 0,32354 | 88,00% |

Waktunya sekitar 12 detik per epoch. Akurasi uji akhirnya **88%**, di atas baseline (sekitar 83%). Akurasi latih dan uji juga berdekatan,
jadi belum terlihat tanda overfitting. Jika waktunya sepuluh kali lebih lama, atau metriknya berbeda jauh, periksa kembali kodemu.

!!! tip "Jalankan ulang dari model baru"
    Jika sel training dijalankan dua kali, training **melanjutkan** bobot yang sudah terlatih, sehingga Epoch 0 langsung mulai dengan
    akurasi tinggi. Untuk mengulang dari awal, jalankan lagi sel pembuatan `model_2`, lalu sel loss dan optimizer, baru sel training.

## Dictionary hasil

```python
model_2_results = eval_model(model=model_2,
                             data_loader=test_dataloader,
                             loss_fn=loss_fn,
                             accuracy_fn=accuracy_fn,
                             device=device)
model_2_results
```

```text title="Output"
{'model_name': 'FashionMNISTModelV2',
 'model_loss': 0.32354098558425903,
 'model_acc': 87.99920127795527}
```

Hasilnya dictionary berisi `model_name`, `model_loss`, dan `model_acc`. Nilainya sama dengan test loss dan test accuracy di Epoch 2
(0,32354 dan 88,00%), karena model dan data ujinya sama. Akurasinya mengalahkan baseline `model_0_results` (sekitar 83%). CNN terbukti
berguna di sini. Berikutnya kita bandingkan hasil semua model.

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan.

Kode ini melatih model terlebih dahulu, jadi perlu waktu sebelum hasil akhirnya muncul.

```python
import requests
from pathlib import Path
from timeit import default_timer as timer

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor
from tqdm.auto import tqdm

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

def print_train_time(start: float, end: float, device: torch.device = None):
    """Mencetak selisih antara waktu mulai dan waktu selesai."""
    total_time = end - start
    print(f"Train time on {device}: {total_time:.3f} seconds")
    return total_time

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

torch.manual_seed(42)
torch.cuda.manual_seed(42)  # agar eksperimen di CUDA sereproduksibel mungkin

# Ukur waktu
train_time_start_model_2 = timer()

# Training dan testing, tiga epoch agar eksperimen singkat
epochs = 3
for epoch in tqdm(range(epochs)):
    print(f"Epoch: {epoch}\n---------")
    train_step(model=model_2,
               data_loader=train_dataloader,
               loss_fn=loss_fn,
               optimizer=optimizer,
               accuracy_fn=accuracy_fn,
               device=device)
    test_step(model=model_2,
              data_loader=test_dataloader,
              loss_fn=loss_fn,
              accuracy_fn=accuracy_fn,
              device=device)

train_time_end_model_2 = timer()
total_train_time_model_2 = print_train_time(start=train_time_start_model_2,
                                            end=train_time_end_model_2,
                                            device=device)

def eval_model(model: torch.nn.Module,
               data_loader: torch.utils.data.DataLoader,
               loss_fn: torch.nn.Module,
               accuracy_fn,
               device: torch.device = device):
    """Mengembalikan dictionary berisi hasil model yang memprediksi pada data_loader."""
    loss, acc = 0, 0
    model.eval()
    with torch.inference_mode():
        for X, y in tqdm(data_loader):
            # Jadikan data device agnostic
            X, y = X.to(device), y.to(device)

            # Forward pass
            y_pred = model(X)

            # Akumulasikan loss dan akurasi per batch
            loss += loss_fn(y_pred, y)
            acc += accuracy_fn(y_true=y,
                               y_pred=y_pred.argmax(dim=1))

        # Rata-ratakan
        loss /= len(data_loader)
        acc /= len(data_loader)

    return {"model_name": model.__class__.__name__,
            "model_loss": loss.item(),
            "model_acc": acc}

model_2_results = eval_model(model=model_2,
                             data_loader=test_dataloader,
                             loss_fn=loss_fn,
                             accuracy_fn=accuracy_fn,
                             device=device)
model_2_results
```

## Ringkasan

- `train_step` dan `test_step` membuat melatih CNN hanya beberapa baris.
- Matikan `print` bentuk di `forward` sebelum training.
- CNN (`model_2`) mengalahkan baseline dari sisi akurasi, dengan waktu training yang lebih lama.
