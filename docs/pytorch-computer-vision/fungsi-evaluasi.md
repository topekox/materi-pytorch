# Fungsi Evaluasi

## Learning objectives

- Membuat fungsi yang mengevaluasi model apa pun dan mengembalikan hasilnya dalam `dict`.
- Memahami mengapa kode yang diulang sebaiknya dijadikan fungsi.
- Mendapatkan hasil `model_0` pada data uji.

Setelah training, kita ingin membuat prediksi dan mengevaluasi model. Karena kita akan membangun beberapa model (`model_0`,
`model_1`, `model_2`, dan seterusnya), kita buat **fungsi** yang menerima model, lalu mengembalikan hasilnya. Hasilnya nanti bisa
dibandingkan. Prinsipnya: jika sebuah kode akan ditulis berulang, jadikan fungsi. (Training dan testing loop pun nanti akan
dibuat menjadi fungsi.)

## Fungsinya

```python
def eval_model(model: torch.nn.Module,
               data_loader: torch.utils.data.DataLoader,
               loss_fn: torch.nn.Module,
               accuracy_fn):
    """Mengembalikan dictionary berisi hasil model yang memprediksi pada data_loader."""
    loss, acc = 0, 0
    with torch.inference_mode():
        for X, y in tqdm(data_loader):
            # Forward pass
            y_pred = model(X)

            # Akumulasikan loss dan akurasi per batch
            loss += loss_fn(y_pred, y)
            acc += accuracy_fn(y_true=y,
                               y_pred=y_pred.argmax(dim=1))

        # Rata-ratakan loss dan akurasi per batch
        loss /= len(data_loader)
        acc /= len(data_loader)

    return {"model_name": model.__class__.__name__,  # hanya jika model dibuat dari class
            "model_loss": loss.item(),
            "model_acc": acc}
```

Penjelasan:

- Fungsi ini sama dengan testing loop sebelumnya, tetapi dibuat umum: model, `DataLoader`, loss function, dan fungsi akurasi
  diberikan lewat parameter, jadi bisa dipakai dengan hampir semua model dan data loader. (Fungsi akurasi pun kita berikan
  sebagai parameter.)
- Keluaran mentah model adalah logit. Untuk mendapat label, kita ambil `argmax(dim=1)` (tanpa langkah softmax pun indeks logit
  terbesar sama).
- Hasilnya `dict`. Nama model diambil dari nama class-nya lewat `model.__class__.__name__`. Ini hanya berfungsi bila model dibuat dari
  class, jadi pastikan tiap model punya nama class berbeda jika ingin memakai cara ini.
- `loss.item()` mengubah loss menjadi satu angka. Akurasi sudah berupa angka biasa.
- Fungsi seperti ini bebas kamu buat sendiri sesuai kebutuhan model dan datamu. Ini hanya salah satu contoh.

## Memakainya

```python
model_0_results = eval_model(model=model_0,
                             data_loader=test_dataloader,
                             loss_fn=loss_fn,
                             accuracy_fn=accuracy_fn)
model_0_results
```

Contoh hasil saat dijalankan di Google Colab dengan CPU:

```text title="Output"
100%|██████████| 313/313 [00:01<00:00, 288.11it/s]
{'model_name': 'FashionMNISTModelV0',
 'model_loss': 0.47663894295692444,
 'model_acc': 83.42651757188499}
```

Cara membacanya:

| Bagian | Artinya |
| --- | --- |
| `313/313` | semua batch data uji sudah diproses (10.000 gambar dibagi 32 per batch) |
| `288.11it/s` | rata-rata 288 batch per detik |
| `model_name` | nama class model |
| `model_loss` | rata-rata loss per batch pada data uji, sekitar 0,477 |
| `model_acc` | rata-rata akurasi per batch pada data uji, sekitar 83,43% |

Loss dan akurasinya sama dengan hasil uji pada epoch terakhir di [Training Loop per Batch](training-loop-batch.md) (`0.47664` dan
`83.43`), karena model dan data ujinya sama. Nilaimu bisa sedikit berbeda, tetapi harus di kisaran yang sama.

Kita bisa memakai ulang dictionary ini nanti: jika ada `model_1_results` dan `model_2_results`, semuanya bisa dibandingkan.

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

def print_train_time(start: float, end: float, device: torch.device = None):
    """Mencetak selisih antara waktu mulai dan waktu selesai."""
    total_time = end - start
    print(f"Train time on {device}: {total_time:.3f} seconds")
    return total_time

# Atur seed dan mulai timer
torch.manual_seed(42)
train_time_start_on_cpu = timer()

# Jumlah epoch (sengaja kecil agar eksperimen cepat)
epochs = 3

for epoch in tqdm(range(epochs)):
    print(f"Epoch: {epoch}\n-------")

    ### Training
    train_loss = 0

    # Loop melalui batch data latih
    for batch, (X, y) in enumerate(train_dataloader):
        model_0.train()

        # 1. Forward pass
        y_pred = model_0(X)

        # 2. Hitung loss (per batch)
        loss = loss_fn(y_pred, y)
        train_loss += loss  # akumulasikan loss tiap batch

        # 3. Zero grad
        optimizer.zero_grad()

        # 4. Backpropagation
        loss.backward()

        # 5. Optimizer step (sekali per batch)
        optimizer.step()

        # Cetak berapa sampel yang sudah dilihat
        if batch % 400 == 0:
            print(f"Looked at {batch * len(X)}/{len(train_dataloader.dataset)} samples")

    # Rata-ratakan loss latih per batch
    train_loss /= len(train_dataloader)

    ### Testing
    test_loss, test_acc = 0, 0
    model_0.eval()
    with torch.inference_mode():
        for X_test, y_test in test_dataloader:
            # 1. Forward pass
            test_pred = model_0(X_test)

            # 2. Loss (akumulasi)
            test_loss += loss_fn(test_pred, y_test)

            # 3. Akurasi (akumulasi)
            test_acc += accuracy_fn(y_true=y_test, y_pred=test_pred.argmax(dim=1))

        # Rata-ratakan loss dan akurasi uji per batch
        test_loss /= len(test_dataloader)
        test_acc /= len(test_dataloader)

    # Cetak hasil
    print(f"\nTrain loss: {train_loss:.4f} | Test loss: {test_loss:.4f}, Test acc: {test_acc:.4f}")

# Hitung waktu training
train_time_end_on_cpu = timer()
total_train_time_model_0 = print_train_time(start=train_time_start_on_cpu,
                                            end=train_time_end_on_cpu,
                                            device=str(next(model_0.parameters()).device))

def eval_model(model: torch.nn.Module,
               data_loader: torch.utils.data.DataLoader,
               loss_fn: torch.nn.Module,
               accuracy_fn):
    """Mengembalikan dictionary berisi hasil model yang memprediksi pada data_loader."""
    loss, acc = 0, 0
    with torch.inference_mode():
        for X, y in tqdm(data_loader):
            # Forward pass
            y_pred = model(X)

            # Akumulasikan loss dan akurasi per batch
            loss += loss_fn(y_pred, y)
            acc += accuracy_fn(y_true=y,
                               y_pred=y_pred.argmax(dim=1))

        # Rata-ratakan loss dan akurasi per batch
        loss /= len(data_loader)
        acc /= len(data_loader)

    return {"model_name": model.__class__.__name__,  # hanya jika model dibuat dari class
            "model_loss": loss.item(),
            "model_acc": acc}

model_0_results = eval_model(model=model_0,
                             data_loader=test_dataloader,
                             loss_fn=loss_fn,
                             accuracy_fn=accuracy_fn)
model_0_results
```

## Ringkasan

- `eval_model` menerima model, data loader, loss function, dan fungsi akurasi, lalu mengembalikan `dict` hasilnya.
- Kode yang ditulis berulang sebaiknya dijadikan fungsi.
- Dictionary hasil memudahkan membandingkan beberapa model.
