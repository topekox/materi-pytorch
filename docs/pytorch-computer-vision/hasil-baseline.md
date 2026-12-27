# Hasil Baseline

## Learning objectives

- Menjalankan training model baseline dan membaca hasilnya.
- Menilai apakah hasil di lingkunganmu masih "sewajarnya".
- Menyadari bahwa baseline ini menjadi pembanding untuk model berikutnya.

## Menjalankan training

Saat sel pada sub-bab sebelumnya dijalankan, kemungkinan muncul error indentasi (`IndentationError`) karena satu baris
bergeser satu spasi. Ini sangat umum: kode yang tampak benar bisa gagal hanya karena posisinya meleset satu spasi. Rapikan
indentasi baris demi baris agar sejajar dengan yang seharusnya.

Setelah diperbaiki, progress bar `tqdm` muncul dan menampilkan epoch yang sedang berjalan. Pesan `Looked at ...` menunjukkan
berapa sampel yang sudah dilihat dari 60.000. Training tiga epoch berjalan cepat karena datasetnya kecil.

Hasil yang diamati pada percobaan di sini:

- **Akurasi uji sekitar 83%**: untuk 100 gambar, model menebak benar sekitar 83. Itu baseline yang cukup bagus untuk model
  linear **tanpa** non-linearitas.
- Loss latih dan loss uji sama-sama menurun (di kisaran sekitar 0,45 sampai 0,48).
- Waktu training sekitar 20 detik di CPU.

Contoh lain, dari satu kali menjalankan di Google Colab dengan CPU (27,9 detik):

| Epoch | Loss latih | Loss uji | Akurasi uji |
| --- | --- | --- | --- |
| 0 | 0,59039 | 0,50954 | 82,04% |
| 1 | 0,47633 | 0,47989 | 83,20% |
| 2 | 0,45503 | 0,47664 | 83,43% |

Output lengkapnya ada di sub-bab [Training Loop per Batch](training-loop-batch.md).

!!! note "Angkamu bisa berbeda"
    Angka bisa sedikit berbeda dari di atas karena sifat acak machine learning, walau seed sudah diatur. Yang penting masih berada
    di "kisaran yang sama". Jika akurasimu 25% (bukan 83%), kemungkinan ada yang salah. Jika 83,6%, itu wajar. Untuk
    waktu training, hasilnya sangat bergantung pada perangkat keras yang dipakai. Jika waktunya sepuluh kali lebih lama,
    kemungkinan ada masalah; jika sepuluh kali lebih cepat, bagus.

Hasil ini menjadi **baseline** yang akan kita coba perbaiki: akurasi sekitar 83% dan waktu training sekitar 20 detik. Nanti kita
lihat apa yang bisa dilakukan dengan model di GPU, lalu dengan convolutional neural network.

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

- Error indentasi sering terjadi dan solusinya merapikan spasi.
- Baseline linear (tanpa non-linearitas) mencapai akurasi uji sekitar 83% dengan training sekitar 20 detik di CPU.
- Angka persis bergantung pada perangkat keras dan keacakan. Perhatikan "kisarannya".
