# Evaluasi dengan Device

## Learning objectives

- Mendapatkan dictionary hasil untuk `model_1`.
- Mengenali error ketidakcocokan device antara data dan model.
- Memperbarui `eval_model` agar device agnostic.

Sebelum eksperimen berikutnya, kita buat dictionary hasil untuk `model_1`, seperti `model_0_results`. Nanti semua hasil model bisa
dibandingkan karena semuanya berformat dictionary.

```python
model_1_results = eval_model(model=model_1,
                             data_loader=test_dataloader,
                             loss_fn=loss_fn,
                             accuracy_fn=accuracy_fn)
model_1_results
```

## Error device

Kode ini menghasilkan error. Bagian terpentingnya ada di baris terakhir:

```text title="Output"
RuntimeError: Expected all tensors to be on the same device, but got mat1 is on cpu, different from other tensors on cuda:0
(when checking argument in method wrapper_CUDA_addmm)
```

- `mat1 is on cpu`: data gambar (`X`) yang masuk ke layer linear masih di CPU.
- `other tensors on cuda:0`: bobot dan bias `model_1` ada di GPU.

Bunyi pesannya bisa sedikit berbeda, tergantung versi PyTorch.

Ini salah satu jebakan di PyTorch, dan di deep learning pada umumnya. Ada pepatah bahwa *model deep learning gagal secara diam-diam*
(*fail silently*). Penyebabnya: data dan model berada di perangkat yang berbeda. `model_1` sudah di GPU, sedangkan `eval_model` yang
kita tulis sebelumnya tidak memindahkan data ke device, sehingga data masih di CPU.

Tiga error terbesar di deep learning:

1. **Ketidakcocokan bentuk** (*shape mismatch*) antara data dan model.
2. **Ketidakcocokan device** antara data dan model (yang baru kita alami).
3. **Ketidakcocokan tipe data** (*dtype*): data bertipe salah untuk dihitung.

## Perbaikan: device agnostic

Sama seperti di `train_step` dan `test_step`, kita pindahkan data ke device target di dalam `eval_model`, dan kita tambahkan parameter
`device` agar bisa diatur ke perangkat mana pun.

```python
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
```

Ingat: jika memungkinkan, selalu tulis kode device agnostic. Jalankan ulang pembuatan dictionary hasil:

```python
model_1_results = eval_model(model=model_1,
                             data_loader=test_dataloader,
                             loss_fn=loss_fn,
                             accuracy_fn=accuracy_fn,
                             device=device)
model_1_results
```

Kini berhasil. Contoh hasil di Google Colab dengan GPU T4:

```text title="Output"
100%|██████████| 313/313 [00:01<00:00, 271.00it/s]
{'model_name': 'FashionMNISTModelV1',
 'model_loss': 0.8936042785644531,
 'model_acc': 66.70327476038338}
```

- `313/313`: seluruh batch data uji sudah dievaluasi.
- Loss dan akurasinya sama dengan hasil uji epoch terakhir di sub-bab [Melatih Model V1](melatih-model-v1.md) (0.89360 dan 66.70%),
  karena model dan data ujinya sama. Di sini angkanya hanya tidak dibulatkan.

Dibandingkan dengan `model_0_results` (loss 0,477 dan akurasi 83,43%), baseline masih unggul. Tidak masalah. Sub-bab berikutnya
meningkatkan levelnya ke **convolutional neural network**.

Jika angkamu sedikit berbeda dari contoh, itu wajar karena keacakan. Tetapi jika berbeda jauh, periksa kembali apakah ada sel yang
belum dijalankan dengan benar.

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

# Mulai timer
train_time_start_on_gpu = timer()

# Jumlah epoch (sama seperti sebelumnya agar eksperimen sebanding)
epochs = 3

# Loop optimisasi dan evaluasi dengan train_step dan test_step
for epoch in tqdm(range(epochs)):
    print(f"Epoch: {epoch}\n---------")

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

train_time_end_on_gpu = timer()
total_train_time_model_1 = print_train_time(start=train_time_start_on_gpu,
                                            end=train_time_end_on_gpu,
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

model_1_results = eval_model(model=model_1,
                             data_loader=test_dataloader,
                             loss_fn=loss_fn,
                             accuracy_fn=accuracy_fn,
                             device=device)
model_1_results
```

## Ringkasan

- Dictionary hasil memudahkan membandingkan beberapa model.
- Data dan model harus berada di device yang sama, jika tidak muncul `RuntimeError`.
- Tiga error terbesar: ketidakcocokan bentuk, device, dan tipe data.
- Tambahkan parameter `device` dan `.to(device)` agar fungsi evaluasi device agnostic.
