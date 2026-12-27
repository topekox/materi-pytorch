# Training Loop per Batch

## Learning objectives

- Menulis training loop dan testing loop yang berjalan di atas batch data.
- Menghitung loss per batch lalu merata-ratakannya per epoch.
- Memakai `tqdm` untuk progress bar.

Karena data sudah dipecah menjadi batch oleh `DataLoader`, training loop-nya sedikit berbeda dari yang pernah kita tulis.
Jika notebook terputus (misalnya runtime Colab terputus semalam), jalankan ulang semua sel di atasnya dengan **Run before**
agar data dan `helper_functions.py` diunduh lagi.

!!! important "Optimizer memperbarui sekali per batch"
    Optimizer memperbarui parameter model **sekali per batch**, bukan sekali per epoch. Pemanggilan `optimizer.step()` berada di
    dalam loop batch. Inilah salah satu keuntungan mini-batch: selain lebih hemat memori (tidak memuat 60.000 gambar sekaligus),
    model diperbarui setiap batch, bukan menunggu melihat seluruh dataset.

## Rencana

1. Loop melalui epoch.
2. Loop melalui batch data latih, lakukan langkah training, dan hitung **loss latih per batch**.
3. Loop melalui batch data uji, lakukan langkah testing, dan hitung **loss uji per batch**.
4. Cetak hasilnya.
5. Ukur waktunya.

Model dilatih dan dievaluasi dalam satu loop yang sama.

## `tqdm`

`tqdm` adalah progress bar Python yang sangat baik dan ringan, dan sudah tersedia di Google Colab. Kita memakai `tqdm.auto` yang
otomatis memilih jenis progress bar sesuai lingkungan (notebook Jupyter berbeda dari skrip Python). Cukup bungkus iterator
dengan `tqdm`.

## Kodenya

```python
from tqdm.auto import tqdm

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
```

Penjelasan:

- `enumerate(train_dataloader)` memberi nomor batch (`batch`) beserta `(X, y)`: `X` adalah fitur (gambar) dan `y` label. Konvensinya
  memanggil fitur `X` dan label `y`.
- `model_0.train()` dipanggil untuk memastikan mode training (walau itu bawaannya).
- `train_loss` dimulai dari 0 dan **diakumulasikan** tiap batch. Di akhir loop batch (sudah di dalam loop epoch) kita bagi dengan
  jumlah batch, sehingga menjadi **rata-rata loss per batch** untuk epoch itu. Tanpa pembagian, nilainya akan sangat besar.
- Pencetakan tiap 400 batch (kira-kira lima kali per epoch dari ±1875 batch) menampilkan `0`, `12800`, `25600`, `38400`, dan
  `51200` sampel dari 60.000, karena `batch * len(X)` dengan `len(X) = 32`. Angka 400 bisa diubah sesukamu.
- Pada testing, tidak ada langkah optimizer, hanya forward pass dan perhitungan loss serta akurasi. Digunakan nama `X_test` dan
  `y_test` agar tidak tertukar dengan `X` dan `y` di atas.
- `test_pred.argmax(dim=1)`: keluaran mentah model berupa **logit**. Fungsi akurasi membutuhkan label sebenarnya dan label
  prediksi dalam format yang sama, jadi kita ambil `argmax` untuk mendapatkan indeks logit terbesar sebagai label prediksi.
  Kita bisa melewatkan softmax, karena `argmax` pada logit memberi indeks yang sama.
- Kita **tidak** menghitung akurasi pada data latih, hanya pada data uji.
- `str(next(model_0.parameters()).device)` adalah cara mengecek perangkat tempat parameter model berada (di sini CPU).
- Belum ada fungsi untuk loop ini. Kita menulisnya berulang agar terbiasa, dan akan membungkusnya menjadi fungsi nanti.

Ingat: jika ragu, ketik dan jalankan kodenya. Sub-bab berikutnya menjalankannya.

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
```

## Ringkasan

- Loss dihitung dan optimizer diperbarui **per batch**, lalu loss dirata-ratakan per epoch.
- `tqdm` memberi progress bar dengan satu baris kode.
- Pada evaluasi, `argmax(dim=1)` mengubah logit menjadi label sebelum dihitung akurasinya.
