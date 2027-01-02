# Plot Prediksi

## Learning objectives

- Memplot sampel gambar beserta label prediksi dan label sebenarnya.
- Memberi warna judul sesuai benar atau salahnya prediksi.
- Menemukan pola kesalahan model dan kemungkinan label yang membingungkan.

Kita punya kelas prediksi dan label asli. Karena yang diprediksi adalah gambar, kita plot gambarnya bersama prediksinya, mengikuti motto
*visualize, visualize, visualize*.

## Kodenya

```python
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
```

![Output: sembilan gambar dalam kisi 3 × 3, semuanya berjudul hijau karena prediksi sama dengan label asli](../assets/images/output-plot-prediksi.png)

Di setiap judul, `Pred` adalah tebakan model dan `Truth` adalah label asli. Urutan gambarnya dari kiri ke kanan, lalu ke bawah, sama
dengan urutan di `pred_classes`. Output ini berasal dari Google Colab.

- Grafik 3 × 3 cocok untuk sembilan sampel. Jumlahnya bebas diubah.
- `i + 1` dipakai sebagai indeks subplot karena indeks tidak boleh dimulai dari nol.
- `squeeze()` menghapus dimensi channel agar bisa diplot.
- Label teks didapat dengan mengindeks `class_names` memakai label angka, supaya mudah dibaca manusia.
- Judul berwarna **hijau** untuk prediksi benar dan **merah** untuk yang salah. Sebagai tambahan, kamu juga bisa menampilkan probabilitas prediksi
  di judul.
- `plt.axis(False)` mematikan sumbu agar ruang gambar lebih luas.

## Mengamati hasil

Pada sampel acak bawaan seed 42, semua prediksi benar (9 dari 9, semua judulnya hijau), yang cukup bagus. Sembilan gambar terlalu sedikit
untuk menilai model: akurasinya pada seluruh data uji sekitar 88%, jadi kira-kira 1 dari 8 tebakan masih salah.

Perhatikan juga gambar kedua. Tebakannya benar (*Trouser*), padahal di sub-bab [Prediksi Acak](prediksi-acak.md) modelnya hanya yakin
45,83%. Judul hijau berarti tebakannya benar, bukan berarti modelnya yakin.

Ulangi dengan sampel acak lain
(hapus seed lalu ambil sembilan sampel baru) dan jalankan sel prediksi dan plotnya lagi. Terkadang semua benar; terkadang ada yang salah.

Contoh kesalahan yang ditemukan:

- Prediksi *dress* padahal sebenarnya *coat*. Gambarnya memang bisa terlihat seperti gaun.
- Prediksi *dress* padahal sebenarnya *shirt* (agak panjang untuk kemeja, tetapi masih masuk akal).
- Prediksi *pullover* padahal sebenarnya *coat*.
- Prediksi *T-shirt/top* padahal sebenarnya *shirt*.

Kesalahan yang menarik adalah yang paling informatif. Pada dataset besar mana pun, bisa ada label yang salah (sekadar karena hukum bilangan besar).
Itu alasan membandingkan prediksi dan label asli pada banyak sampel acak: mengetahui apakah hasil model sebenarnya lebih baik atau lebih buruk
dari yang tampak pada angka akurasi. Label yang tumpang tindih, misalnya *T-shirt/top* dan *shirt*, bisa membingungkan manusia juga. Model bisa
memberi tahu kita sesuatu tentang data kita.

Sub-bab berikutnya memeriksa kebingungan ini lewat **confusion matrix**.

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan.

Kode ini melatih model terlebih dahulu, jadi perlu waktu sebelum hasil akhirnya muncul.

```python
import requests
import random
from pathlib import Path
from timeit import default_timer as timer

import matplotlib.pyplot as plt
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
```

## Ringkasan

- Plot gambar sampel bersama label prediksi dan label asli (judul hijau jika benar, merah jika salah).
- Lihat banyak sampel acak, terutama kesalahan, untuk memahami perilaku model.
- Kesalahan model bisa mengungkap label yang ambigu atau salah pada dataset.
