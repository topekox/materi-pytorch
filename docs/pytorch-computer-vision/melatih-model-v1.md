# Melatih Model V1

## Learning objectives

- Melatih `model_1` memakai `train_step` dan `test_step`.
- Membandingkan hasil dan waktu training di CPU dan GPU.
- Memahami mengapa GPU tidak selalu lebih cepat.

## Loop optimisasi

Kita gabungkan dua fungsi tadi. Model ini memakai layer non-linear dan berjalan di GPU, jadi kita bandingkan lamanya dengan
model di CPU.

```python
from timeit import default_timer as timer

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
```

- Seluruh loop optimisasi hanya beberapa baris, berkat fungsi yang sudah dibuat.
- Optimizer dan loss function sudah dibuat pada sub-bab sebelumnya. Boleh ditaruh di sini juga agar semuanya di satu tempat.
- `train_step` tidak butuh nama parameter yang salah. (Kalau muncul error `unexpected keyword`, periksa nama parameternya:
  misalnya `loss_fn`, bukan `loss`.)
- Karena kita ingin membandingkan dengan `model_0`, jumlah epoch dibuat sama (tiga).

## Hasil

Selama training, progress bar muncul dan hasil dicetak di akhir tiap epoch: loss latih, akurasi latih, loss uji, dan akurasi uji.
Contoh hasil saat dijalankan di Google Colab dengan GPU T4:

```text title="Output"
100%|██████████| 3/3 [00:29<00:00,  9.81s/it]
Epoch: 0
---------
Train loss: 0.91147 | Train acc: 66.28%
Test loss: 0.91090 | Test acc: 66.35%

Epoch: 1
---------
Train loss: 0.87764 | Train acc: 67.33%
Test loss: 0.88830 | Test acc: 67.05%

Epoch: 2
---------
Train loss: 0.85843 | Train acc: 67.83%
Test loss: 0.89360 | Test acc: 66.70%

Train time on cuda: 29.352672 seconds
```

!!! note "Model ini sudah dilatih satu epoch sebelumnya"
    Pada percobaan ini, `train_step` sudah dipanggil sekali di sub-bab [Fungsi Test Step](test-step.md), jadi `model_1` berlatih total
    empat epoch. Untuk memulai dari awal, jalankan ulang sel pembuatan `model_1` **dan** sel optimizer sebelum loop ini. Kode lengkap di
    bawah memulai dari awal, jadi angkanya akan berbeda.

Loss latih turun dan akurasi latih naik tiap epoch. Pada data uji perbaikannya kecil, dan di epoch terakhir sedikit memburuk.

Dibandingkan dengan `model_0` yang dijalankan di sesi Colab yang sama:

| | `model_0` (baseline, CPU) | `model_1` (ReLU, GPU) |
| --- | --- | --- |
| Loss uji | 0,477 | 0,894 |
| Akurasi uji | 83,43% | 66,70% |
| Waktu training 3 epoch | 26,9 detik | 29,4 detik |

- `model_1` **tidak mengalahkan** baseline, walaupun berlatih satu epoch lebih banyak.
- Training di GPU di sini justru **sedikit lebih lambat** daripada baseline di CPU.

Angka di lingkunganmu bisa berbeda. Machine learning memakai keacakan, dan GPU yang dipakai bisa berbeda dengan yang dipakai di
sini. Jika angkamu sepuluh kali lebih tinggi, periksa kodemu; jika sepuluh
kali lebih rendah, berarti hardware-mu cepat.

## Mengapa GPU tidak lebih cepat?

Penyebabnya kemungkinan karena dataset kita tidak terlalu kompleks dan modelnya tidak terlalu besar: hanya beberapa layer dan 60.000
gambar 28 × 28. Makin banyak parameter model dan makin banyak fitur data, makin lama waktunya. Dan bahkan kadang model justru
**lebih cepat di CPU** daripada GPU untuk kode yang sama.

!!! note "Mengapa model bisa lebih cepat di CPU?"
    Bergantung pada data dan perangkat keras, ada dua alasan utama:

    1. **Overhead menyalin data dan model** ke dan dari GPU lebih besar daripada keuntungan komputasi yang ditawarkan GPU.
       Data secara bawaan ada di CPU. Menyalinnya ke memori GPU memerlukan waktu, dan meskipun GPU menghitung lebih cepat begitu data
       ada di sana, tetap ada bolak-balik antara CPU dan GPU.
    2. **CPU yang dipakai lebih mumpuni** dalam kemampuan komputasi daripada GPU-nya. Ini lebih jarang. Biasanya GPU modern lebih
       cepat menjalankan algoritma deep learning, tetapi waktu komputasi sangat bergantung pada perangkat kerasmu.

    Keuntungan kecepatan terbesar dari GPU didapat pada model yang lebih besar, dataset yang lebih besar, dan layer yang
    lebih berat secara komputasi.

Bacaan tambahan yang bagus tentang cara memaksimalkan GPU: artikel *Making Deep Learning Go Brrrr From First Principles* (Horace He,
yang bekerja di PyTorch). Isinya membahas komputasi, *bandwidth* (biaya memindahkan data dari satu tempat ke tempat lain,
seperti menyalin dari CPU ke GPU), dan *overhead* (semua hal lain). Mungkin ada istilah yang belum familier, itu tidak apa-apa.

## Kesimpulan sementara

Saat ini model baseline justru berkinerja terbaik dari sisi hasil. Di percobaan ini, baseline lebih akurat
daripada `model_1` dan juga sedikit lebih cepat. Jadi, kita harus terus bereksperimen.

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
```

## Ringkasan

- `train_step` dan `test_step` membuat loop optimisasi hanya beberapa baris.
- `model_1` (non-linear, GPU) tidak mengalahkan baseline pada percobaan ini, dan training-nya sedikit lebih lambat.
- GPU tidak selalu lebih cepat karena overhead penyalinan data dan skala data/model yang kecil.
- Baseline tetap yang terbaik sejauh ini. Lanjutkan bereksperimen.
