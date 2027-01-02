# Simpan dan Muat Model

## Learning objectives

- Menyimpan `state_dict` model CNN terbaik ke file.
- Memuat kembali ke instance model baru.
- Memastikan hasil model yang dimuat sama dengan model asli.

Setelah dievaluasi, CNN kita cukup bagus, jadi kita ekspor ke file agar bisa dipakai di tempat lain, lalu kita muat kembali untuk memastikan
penyimpanannya benar. Ini langkah terakhir alur kerja: *save and reload your trained model*. (Bagian ini sudah pernah dibahas di bab PyTorch Workflow.)

## Menyimpan

```python
from pathlib import Path

# Buat direktori model
MODEL_PATH = Path("models")
MODEL_PATH.mkdir(parents=True,
                 exist_ok=True)

# Buat path penyimpanan model
MODEL_NAME = "03_pytorch_computer_vision_model_2.pth"
MODEL_SAVE_PATH = MODEL_PATH / MODEL_NAME
MODEL_SAVE_PATH
```

```text title="Output"
PosixPath('models/03_pytorch_computer_vision_model_2.pth')
```

(Pada Windows, tipenya `WindowsPath`.)

- `mkdir(parents=True, exist_ok=True)` membuat direktori beserta induknya, dan tidak error jika sudah ada.
- Menyimpan nama path ke variabel (`MODEL_SAVE_PATH`) membuat kita tidak perlu mengetik ulang path yang rawan salah ketik.
- Ekstensi `.pth` (atau `.pt`) lazim untuk model PyTorch.
- Memecah struktur direktori seperti ini (`data`, `models`, file helper) adalah cara yang baik untuk mengatur proyek.

```python
# Simpan state_dict model
print(f"Saving model to: {MODEL_SAVE_PATH}")
torch.save(obj=model_2.state_dict(),
           f=MODEL_SAVE_PATH)
```

```text title="Output"
Saving model to: models/03_pytorch_computer_vision_model_2.pth
```

`state_dict` berisi parameter yang dipelajari model (bobot dan bias). Saat `model_2` pertama dibuat, nilainya acak. Setelah dilatih, nilainya
sudah diperbarui sehingga mewakili data latih. Folder `models` kini berisi file model.

## Memuat

Karena yang disimpan hanya `state_dict`, kita harus membuat **instance baru** dari class `FashionMNISTModelV2`. (Jika seluruh model disimpan,
kita bisa langsung memuatnya ke variabel baru. Lihat dokumentasi PyTorch tentang berbagai cara menyimpan model.)

```python
# Instance baru dengan parameter yang sama seperti model yang disimpan
torch.manual_seed(42)
loaded_model_2 = FashionMNISTModelV2(input_shape=1,                    # jumlah color channel
                                     hidden_units=10,                  # harus sama dengan model yang disimpan
                                     output_shape=len(class_names))

# Muat state_dict yang tersimpan
loaded_model_2.load_state_dict(torch.load(f=MODEL_SAVE_PATH))

# Kirim ke device target
loaded_model_2 = loaded_model_2.to(device)
```

`input_shape`, `hidden_units`, dan `output_shape` harus **sama** dengan model asli. Jika bentuknya berbeda, akan muncul error bentuk saat memuat
`state_dict`.

## Memastikan hasilnya sama

Mengevaluasi model sama pentingnya dengan melatihnya. Jika model tidak tersimpan dengan benar lalu di-deploy, hasilnya buruk. Karena itu kita evaluasi
model yang dimuat dengan `eval_model` yang sama pada data uji yang sama:

```python
torch.manual_seed(42)

loaded_model_2_results = eval_model(model=loaded_model_2,
                                    data_loader=test_dataloader,
                                    loss_fn=loss_fn,
                                    accuracy_fn=accuracy_fn,
                                    device=device)
loaded_model_2_results
```

```text title="Output"
{'model_name': 'FashionMNISTModelV2',
 'model_loss': 0.32354098558425903,
 'model_acc': 87.99920127795527}
```

Hasilnya harus sangat dekat dengan `model_2_results`. Pada percobaan ini (di Google Colab) keduanya **sama persis**:

| | `model_2_results` (asli) | `loaded_model_2_results` (dimuat) |
| --- | --- | --- |
| `model_loss` | 0.32354098558425903 | 0.32354098558425903 |
| `model_acc` | 87.99920127795527 | 87.99920127795527 |

Artinya bobot hasil training tersimpan dan dimuat dengan benar. Model yang dimuat tidak perlu dilatih lagi. Selisih pada desimal kecil mungkin terjadi karena
presisi penyimpanan, tidak masalah selama beberapa angka pertamanya mirip.

Untuk mengeceknya secara terprogram, pakai `torch.isclose`:

```python
torch.isclose(torch.tensor(model_2_results["model_loss"]),
              torch.tensor(loaded_model_2_results["model_loss"]),
              atol=1e-02)
```

```text title="Output"
tensor(True)
```

`atol` adalah toleransi absolut. Jika kamu mengatur `1e-08`, artinya hasil harus sama sampai delapan desimal, yang cukup ketat. Cukup pastikan hasilnya
sama dalam dua atau tiga desimal. Jika selisihnya besar (lebih dari beberapa desimal), periksa kembali apakah penyimpanan model sudah benar dan seed acak diatur.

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

# Buat direktori model
MODEL_PATH = Path("models")
MODEL_PATH.mkdir(parents=True,
                 exist_ok=True)

# Buat path penyimpanan model
MODEL_NAME = "03_pytorch_computer_vision_model_2.pth"
MODEL_SAVE_PATH = MODEL_PATH / MODEL_NAME
MODEL_SAVE_PATH

# Simpan state_dict model
print(f"Saving model to: {MODEL_SAVE_PATH}")
torch.save(obj=model_2.state_dict(),
           f=MODEL_SAVE_PATH)

# Instance baru dengan parameter yang sama seperti model yang disimpan
torch.manual_seed(42)
loaded_model_2 = FashionMNISTModelV2(input_shape=1,                    # jumlah color channel
                                     hidden_units=10,                  # harus sama dengan model yang disimpan
                                     output_shape=len(class_names))

# Muat state_dict yang tersimpan
loaded_model_2.load_state_dict(torch.load(f=MODEL_SAVE_PATH))

# Kirim ke device target
loaded_model_2 = loaded_model_2.to(device)

torch.manual_seed(42)

loaded_model_2_results = eval_model(model=loaded_model_2,
                                    data_loader=test_dataloader,
                                    loss_fn=loss_fn,
                                    accuracy_fn=accuracy_fn,
                                    device=device)
loaded_model_2_results

torch.isclose(torch.tensor(model_2_results["model_loss"]),
              torch.tensor(loaded_model_2_results["model_loss"]),
              atol=1e-02)
```

## Ringkasan

- Simpan `state_dict` dengan `torch.save`, muat dengan `load_state_dict(torch.load(...))` ke instance baru yang parameternya sama.
- Evaluasi model yang dimuat untuk memastikan hasilnya sama dengan model asli.
- `torch.isclose` memeriksa kedekatan hasil dengan toleransi (`atol`).
