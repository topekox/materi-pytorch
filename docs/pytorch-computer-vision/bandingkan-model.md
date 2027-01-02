# Membandingkan Model

## Learning objectives

- Membandingkan hasil beberapa model dengan `pandas.DataFrame`.
- Menambahkan waktu training ke perbandingan.
- Memahami trade-off antara performa dan kecepatan.

Membandingkan hasil antar eksperimen adalah bagian penting dari eksperimen machine learning. Kita punya tiga dictionary:
`model_0_results`, `model_1_results`, dan `model_2_results`. Karena semuanya memiliki kunci yang sama, kita bisa memasukkannya sebagai list
ke `DataFrame`.

```python
import pandas as pd

compare_results = pd.DataFrame([model_0_results,
                                model_1_results,
                                model_2_results])
compare_results
```

```text title="Output"
            model_name  model_loss  model_acc
0  FashionMNISTModelV0    0.476639  83.426518
1  FashionMNISTModelV1    0.858227  67.681709
2  FashionMNISTModelV2    0.323541  87.999201
```

Hasilnya tabel dengan kolom `model_name`, `model_loss`, dan `model_acc`:

- **Model 0** (baseline, dua layer linear): akurasi sekitar 83,4% dan loss sekitar 0,48.
- **Model 1** (dengan non-linearitas, di GPU): akurasi sekitar 67,7%, lebih buruk daripada baseline.
- **Model 2** (CNN TinyVGG dari CNN Explainer): akurasi sekitar 88,0% dan loss terkecil, hasil terbaik sejauh ini.

Masih banyak eksperimen yang bisa dilakukan:

- Memperbesar `hidden_units` TinyVGG, misalnya menjadi 30.
- Menghilangkan layer non-linear jika non-linearitas tidak membantu.
- Mengubah `kernel_size`, `padding`, atau max pool.
- Melatih lebih lama, misalnya 10 epoch.

Silakan coba sendiri.

## Menambahkan waktu training

```python
compare_results["training_time"] = [total_train_time_model_0,
                                    total_train_time_model_1,
                                    total_train_time_model_2]
compare_results
```

```text title="Output"
            model_name  model_loss  model_acc  training_time
0  FashionMNISTModelV0    0.476639  83.426518      25.985994
1  FashionMNISTModelV1    0.858227  67.681709      28.778599
2  FashionMNISTModelV2    0.323541  87.999201      35.302125
```

Kolom `training_time` dalam satuan detik. CNN paling akurat, tetapi juga paling lama dilatih: sekitar 9 detik lebih lama daripada baseline.

Waktu training ikut dilacak karena penting. Kalau sebuah model hanya selisih sekitar 5% akurasi dari CNN, tetapi bisa training dan inference
sepuluh kali lebih cepat, selisih itu mungkin bisa diterima di bidang yang kamu kerjakan. Ini disebut ***performance-speed tradeoff***.

!!! note "Angkamu bisa berbeda"
    Jika angkamu tidak persis sama, tidak masalah. Jika sangat berbeda, periksa apakah seed acak sudah diatur dengan benar (mungkin perlu
    seed CUDA). Waktu training sangat bergantung pada lingkungan komputasi: model 0 dilatih di CPU, dan CPU/GPU yang dialokasikan
    Google Colab bisa berbeda-beda.

    Output di halaman ini berasal dari Google Colab dengan GPU T4. Model 0 dan Model 1 dilatih ulang, sehingga waktunya, serta loss dan
    akurasi Model 1, sedikit berbeda dari sub-bab sebelumnya.

## Visualisasi

Apakah tambahan waktu training sekitar 9 detik sepadan dengan peningkatan akurasi sekitar 5%? Untuk masalah "mainan" seperti ini, jawabannya
mungkin tidak penting; pada praktiknya itu bergantung pada masalahnya. Kita buat grafik batang horizontal:

```python
compare_results.set_index("model_name")["model_acc"].plot(kind="barh")
plt.xlabel("accuracy (%)")
plt.ylabel("model");
```

![Output: grafik batang akurasi, FashionMNISTModelV2 sekitar 88%, FashionMNISTModelV1 sekitar 68%, dan FashionMNISTModelV0 sekitar 83%](../assets/images/output-bandingkan-model.png)

Grafik ini enak dibagikan: jika ada yang bertanya bagaimana eksperimen FashionMNIST-mu, tunjukkan ini. `FashionMNISTModelV2` adalah CNN yang
mereplikasi arsitektur dari CNN Explainer, dilatih di GPU, dan waktu trainingnya ada di tabel.

Angka di atas kertas belum cukup. Tujuan model computer vision adalah memvisualisasikan prediksi, jadi sub-bab berikutnya membuat prediksi
dengan model terbaik.

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan.

Kode ini melatih model terlebih dahulu, jadi perlu waktu sebelum hasil akhirnya muncul.

```python
import requests
from pathlib import Path
from timeit import default_timer as timer

import matplotlib.pyplot as plt
import pandas as pd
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

# Kode device agnostic
device = "cuda" if torch.cuda.is_available() else "cpu"
device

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

model_0_results = eval_model(model=model_0,
                             data_loader=test_dataloader,
                             loss_fn=loss_fn,
                             accuracy_fn=accuracy_fn,
                             device="cpu")  # model_0 dilatih di CPU
model_0_results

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

model_1_results = eval_model(model=model_1,
                             data_loader=test_dataloader,
                             loss_fn=loss_fn,
                             accuracy_fn=accuracy_fn,
                             device=device)
model_1_results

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

model_2_results = eval_model(model=model_2,
                             data_loader=test_dataloader,
                             loss_fn=loss_fn,
                             accuracy_fn=accuracy_fn,
                             device=device)
model_2_results

compare_results = pd.DataFrame([model_0_results,
                                model_1_results,
                                model_2_results])
compare_results

compare_results["training_time"] = [total_train_time_model_0,
                                    total_train_time_model_1,
                                    total_train_time_model_2]
compare_results

compare_results.set_index("model_name")["model_acc"].plot(kind="barh")
plt.xlabel("accuracy (%)")
plt.ylabel("model");
plt.show()
```

## Ringkasan

- Kumpulkan hasil tiap eksperimen dalam dictionary yang kuncinya sama, lalu gabungkan dengan `pd.DataFrame`.
- Lacak juga waktu training, bukan hanya akurasi.
- Ada trade-off antara performa dan kecepatan yang perlu dipertimbangkan sesuai masalah.
- CNN adalah model terbaik sejauh ini, tetapi masih banyak eksperimen yang bisa dicoba.
