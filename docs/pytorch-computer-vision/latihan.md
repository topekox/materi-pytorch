# Rangkuman dan Latihan

## Learning objectives

- Meninjau seluruh alur kerja computer vision yang sudah dikerjakan.
- Mengetahui latihan dan bacaan tambahan untuk bab ini.

## Yang sudah kita kerjakan

Kita menulis banyak kode PyTorch untuk computer vision:

1. Mengenal pustaka computer vision di PyTorch, terutama `torchvision`.
2. Mengambil dataset **FashionMNIST**. Masih banyak dataset lain di `torchvision.datasets`; coba terapkan langkah yang sama pada dataset lain.
3. Menyiapkan **DataLoader**: mengubah data menjadi batch.
4. Membangun **model baseline**. Langkah penting karena baseline biasanya sederhana dan menjadi pembanding yang ingin diperbaiki lewat eksperimen.
5. Membuat prediksi dan mengevaluasi model 0, serta mengukur waktunya. Kita belajar bahwa GPU tidak selalu mempercepat kode, terutama pada dataset kecil,
   karena ada overhead penyalinan data dari CPU ke GPU.
6. Mencoba model dengan non-linearitas, yang ternyata tidak memperbaiki baseline.
7. Membangun **convolutional neural network** dengan mereplikasi CNN Explainer lewat kode PyTorch murni. Bagian ini paling banyak memakan waktu,
   jadi ulangi berkali-kali dan rujuk situs CNN Explainer untuk memahami apa yang terjadi di balik layar.
8. Membandingkan hasil antar eksperimen: CNN terbaik, walau waktu trainingnya lebih lama (dan waktunya bergantung pada perangkat keras).
9. Membuat dan mengevaluasi **prediksi acak** dengan model terbaik. Memvisualisasikan prediksi membantu memahami apa yang "dipikirkan" model.
10. Membuat **confusion matrix** dengan dua pustaka: `torchmetrics` dan `mlxtend`.
11. **Menyimpan dan memuat** model terbaik, lalu memastikan hasilnya sama.

Kamu sudah menyelesaikan satu masalah computer vision dari awal sampai akhir.

## Latihan

Latihan di bab ini berfokus pada pengulangan kode dari bab ini. Beberapa soal berupa kode, sebagian berupa teks, dan semuanya bisa dikerjakan dengan
merujuk ke materi di atas. Contoh soal pertama: sebutkan tiga bidang industri tempat computer vision digunakan saat ini.

Saran: kerjakan sendiri dulu. Jika buntu, lihat dokumentasi PyTorch, baru terakhir cek contoh solusi.

## Bacaan tambahan

- Untuk memahami CNN secara mendalam (karena kita banyak berfokus pada kode): materi pengantar *Deep Computer Vision* dari MIT.
- Luangkan sekitar 10 menit menjelajahi pustaka `torchvision`, terutama model CNN yang paling umum di `torchvision.models`.
- Untuk lebih banyak model computer vision *pre-trained* di PyTorch, lihat pustaka **`timm`** (PyTorch Image Models), yang kamu mungkin
  temui jika mendalami computer vision.

## Kode lengkap

Seluruh kode bab ini dari awal sampai akhir, berurutan dan bisa langsung dijalankan.

Kode ini melatih model terlebih dahulu, jadi perlu waktu sebelum hasil akhirnya muncul.

```python
import requests
import random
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

torch.manual_seed(42)
fig = plt.figure(figsize=(9, 9))
rows, cols = 4, 4
for i in range(1, rows * cols + 1):
    random_idx = torch.randint(0, len(train_data), size=[1]).item()
    img, label = train_data[random_idx]
    fig.add_subplot(rows, cols, i)
    plt.imshow(img.squeeze(), cmap="gray")
    plt.title(class_names[label])
    plt.axis(False);
plt.show()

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

def make_predictions(model: torch.nn.Module,
                     data: list,
                     device: torch.device = device):
    pred_probs = []
    model.to(device)
    model.eval()
    with torch.inference_mode():
        for sample in data:
            # Siapkan sampel: tambah dimensi batch dan pindahkan ke device
            sample = torch.unsqueeze(sample, dim=0).to(device)

            # Forward pass (keluaran berupa logit)
            pred_logit = model(sample)

            # Logit -> probabilitas prediksi (softmax untuk multiclass)
            pred_prob = torch.softmax(pred_logit.squeeze(), dim=0)

            # Pindahkan ke CPU karena matplotlib tidak bekerja dengan GPU
            pred_probs.append(pred_prob.cpu())

    # Gabungkan list menjadi satu tensor
    return torch.stack(pred_probs)

random.seed(42)

test_samples = []
test_labels = []
for sample, label in random.sample(list(test_data), k=9):
    test_samples.append(sample)
    test_labels.append(label)

# Bentuk sampel pertama
test_samples[0].shape

pred_probs = make_predictions(model=model_2,
                              data=test_samples)

# Dua probabilitas prediksi pertama
pred_probs[:2]

pred_classes = pred_probs.argmax(dim=1)
pred_classes

plt.figure(figsize=(9, 9))
nrows = 3
ncols = 3
for i, sample in enumerate(test_samples):
    # Buat subplot
    plt.subplot(nrows, ncols, i + 1)

    # Plot gambar target
    plt.imshow(sample.squeeze(), cmap="gray")

    # Label prediksi dalam bentuk teks
    pred_label = class_names[pred_classes[i]]

    # Label sebenarnya dalam bentuk teks
    truth_label = class_names[test_labels[i]]

    # Judul plot
    title_text = f"Pred: {pred_label} | Truth: {truth_label}"

    # Ubah warna judul: hijau jika benar, merah jika salah
    if pred_label == truth_label:
        plt.title(title_text, fontsize=10, c="g")
    else:
        plt.title(title_text, fontsize=10, c="r")

    plt.axis(False);
plt.show()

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
from torchmetrics import ConfusionMatrix
from mlxtend.plotting import plot_confusion_matrix

# 2. Siapkan instance confusion matrix dan bandingkan prediksi dengan target
confmat = ConfusionMatrix(num_classes=len(class_names), task="multiclass")
confmat_tensor = confmat(preds=y_pred_tensor,
                         target=test_data.targets)

# 3. Plot confusion matrix
fig, ax = plot_confusion_matrix(
    conf_mat=confmat_tensor.numpy(),  # matplotlib bekerja dengan NumPy
    class_names=class_names,          # label baris dan kolom
    figsize=(10, 7)
)
plt.show()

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

- Alur lengkap: dataset, DataLoader, baseline, eksperimen (non-linearitas, CNN), perbandingan, prediksi, confusion matrix, simpan dan muat model.
- Mulai dari baseline yang sederhana, lalu perbaiki lewat eksperimen.
- Visualisasikan prediksi, jangan hanya mengandalkan angka.
