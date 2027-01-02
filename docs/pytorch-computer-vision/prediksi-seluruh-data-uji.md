# Prediksi pada Seluruh Data Uji

## Learning objectives

- Membuat prediksi pada seluruh data uji.
- Menyiapkan `torchmetrics` dan `mlxtend` untuk confusion matrix.
- Mengecek versi pustaka dan memasangnya jika perlu.

Cara lain untuk mengevaluasi model klasifikasi adalah **confusion matrix**, yaitu cara yang bagus untuk mengevaluasi model klasifikasi secara visual.
Akurasi adalah metrik standar, dan ada juga *precision*, *recall*, *F1-score*, dan confusion matrix.

Langkahnya:

1. Buat prediksi dengan model terlatih pada **seluruh** data uji (sebelumnya hanya sembilan sampel).
2. Buat confusion matrix dengan `torchmetrics.ConfusionMatrix`.
3. Plot confusion matrix dengan `mlxtend.plotting.plot_confusion_matrix`.

`torchmetrics` adalah paket berisi banyak metrik evaluasi (sekitar 25 metrik klasifikasi) yang dibuat dengan gaya PyTorch. `mlxtend`
adalah pustaka bantu yang menyediakan fungsi yang sering dibutuhkan, seperti memplot confusion matrix (dibuat oleh Sebastian Raschka).

## Langkah 1: prediksi pada seluruh data uji

```python
from tqdm.auto import tqdm

# 1. Buat prediksi dengan model terlatih
y_preds = []
model_2.eval()
with torch.inference_mode():
    for X, y in tqdm(test_dataloader, desc="Making predictions..."):
        # Kirim data dan target ke device
        X, y = X.to(device), y.to(device)

        # Forward pass
        y_logit = model_2(X)

        # Logit -> probabilitas -> label
        y_pred = torch.softmax(y_logit, dim=1).argmax(dim=1)  # dim=1: per gambar

        # Pindahkan ke CPU untuk evaluasi
        y_preds.append(y_pred.cpu())

# Gabungkan list tensor menjadi satu tensor
y_pred_tensor = torch.cat(y_preds)
len(y_pred_tensor)
```

```text title="Output"
10000
```

- Isi loopnya seperti testing loop, tetapi tanpa loss dan hasilnya ditambahkan ke list.
- Mengubah logit menjadi probabilitas dengan softmax tidak wajib: kamu bisa melangkahi softmax dan langsung `argmax` pada logit. Di sini
  kita lakukan untuk kelengkapan.
- Hati-hati dengan dimensi pada softmax dan `argmax`. Dimensi yang berbeda memberi hasil berbeda, jadi cek input dan outputnya.
- Hasil dipindahkan ke CPU karena pustaka plotting menginginkannya di CPU.
- `torch.cat` menggabungkan list tensor menjadi satu tensor. Panjangnya **10.000**, satu prediksi per sampel uji (313 batch dengan ukuran 32;
  progress bar menampilkan 313 langkah).

## Memasang pustaka

`torchmetrics` tidak tersedia secara bawaan di Google Colab (saat materi ini ditulis), dan `mlxtend` yang ada di Colab versinya terlalu lama. Fungsi
`plot_confusion_matrix` membutuhkan **`mlxtend` versi 0.19.0 atau lebih baru**. Jika kamu menjalankannya di mesin lokal, pustaka ini mungkin sudah ada.
Maka kita coba impor, dan pasang jika belum:

```python
# Pasang torchmetrics dan mlxtend jika belum ada atau versinya terlalu rendah
try:
    import torchmetrics, mlxtend
    print(f"mlxtend version: {mlxtend.__version__}")
    assert int(mlxtend.__version__.split(".")[1]) >= 19, "mlxtend verison should be 0.19.0 or higher"
except:
    !pip install -q torchmetrics -U mlxtend  # -U untuk memperbarui mlxtend
    import torchmetrics, mlxtend
    print(f"mlxtend version: {mlxtend.__version__}")
```

- Blok `try` mengimpor kedua pustaka dan memastikan versi `mlxtend` minimal 0.19. Jika salah satu gagal, blok `except` memasangnya dengan `pip`
  (tanda `-U` memperbarui `mlxtend`).
- Setelah pemasangan, di Colab kamu mungkin perlu **me-restart runtime** agar versi baru terbaca, lalu menjalankan ulang seluruh sel
  (**Run all**). Jika ada error pada sel yang tidak terkait (misalnya error device yang sama seperti sebelumnya), lanjutkan dengan **Run after**
  pada sel berikutnya. Seluruh model akan dilatih ulang.
- Setelah impor ulang, pastikan `mlxtend` versi 0.19.0 atau lebih tinggi.

Kini kita punya 10.000 prediksi dan pustakanya sudah siap.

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

# 1. Buat prediksi dengan model terlatih
y_preds = []
model_2.eval()
with torch.inference_mode():
    for X, y in tqdm(test_dataloader, desc="Making predictions..."):
        # Kirim data dan target ke device
        X, y = X.to(device), y.to(device)

        # Forward pass
        y_logit = model_2(X)

        # Logit -> probabilitas -> label
        y_pred = torch.softmax(y_logit, dim=1).argmax(dim=1)  # dim=1: per gambar

        # Pindahkan ke CPU untuk evaluasi
        y_preds.append(y_pred.cpu())

# Gabungkan list tensor menjadi satu tensor
y_pred_tensor = torch.cat(y_preds)
len(y_pred_tensor)

# Pasang dulu jika belum ada: pip install -U torchmetrics mlxtend
import torchmetrics, mlxtend

print(f"mlxtend version: {mlxtend.__version__}")  # minimal 0.19.0
```

## Ringkasan

- Confusion matrix adalah cara visual yang kuat untuk mengevaluasi model klasifikasi.
- Buat prediksi pada seluruh data uji, kumpulkan dalam list, lalu `torch.cat` menjadi satu tensor (10.000 elemen).
- Pasang `torchmetrics` dan `mlxtend` (versi 0.19.0 atau lebih tinggi) bila belum tersedia.
