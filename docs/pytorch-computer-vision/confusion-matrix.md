# Confusion Matrix

## Learning objectives

- Membuat confusion matrix dengan `torchmetrics`.
- Memplotnya dengan `mlxtend`.
- Membaca confusion matrix untuk menemukan kelas yang sering tertukar.

Dengan 10.000 prediksi, kita bandingkan prediksi dengan label target pada data uji. Itulah inti evaluasi model: membandingkan prediksi
dengan target.

## Membuat confusion matrix

```python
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
```

![Output: confusion matrix 10 × 10 dengan diagonal gelap; kesalahan terbanyak adalah Shirt yang ditebak T-shirt/top, 148 gambar](../assets/images/output-confusion-matrix.png)

Output ini berasal dari Google Colab. Angkamu bisa sedikit berbeda, tetapi polanya seharusnya mirip.

- `ConfusionMatrix` menerima jumlah kelas (kita punya sepuluh, tercantum di `class_names`). Versi `torchmetrics` yang lebih baru
  juga meminta `task="multiclass"`.
- Instance dipanggil seperti loss function: `preds` berisi prediksi (`y_pred_tensor`) dan `target` berisi label sebenarnya dari `test_data.targets`
  (atribut `targets` pada dataset berisi label).
- Hasilnya adalah tensor confusion matrix. Untuk tampilan lebih bagus, `plot_confusion_matrix` dari `mlxtend` memplotnya. Matplotlib
  bekerja dengan NumPy, jadi tensor diubah dengan `.numpy()`.
- `figsize=(10, 7)` adalah ukuran yang cocok untuk Colab.

## Membaca confusion matrix

Sumbu horizontal adalah **label prediksi**, sumbu vertikal adalah **label sebenarnya**. Confusion matrix yang ideal punya diagonal yang gelap
(semua nilai ada di diagonal) dan tidak ada nilai di luarnya, karena itu berarti label prediksi selalu sama dengan label sebenarnya.

Cara membaca satu baris, misalnya baris **Shirt**: dari 1.000 gambar kemeja, 648 ditebak benar sebagai Shirt, 148 ditebak T-shirt/top,
80 ditebak Coat, 67 ditebak Pullover, dan sisanya kelas lain. Setiap baris berjumlah 1.000, karena data uji punya 1.000 gambar per kelas.

Pada hasil di sini diagonalnya jelas gelap. Jika semua angka di diagonal dijumlahkan, ada 8.798 tebakan benar dari 10.000, atau sekitar 88%,
sesuai dengan akurasi `model_2`. Nilai terbesar di luar diagonal menunjukkan kebingungan model:

| Label sebenarnya | Ditebak sebagai | Jumlah |
| --- | --- | --- |
| Shirt | T-shirt/top | 148 |
| Pullover | Coat | 138 |
| T-shirt/top | Shirt | 90 |
| Coat | Shirt | 84 |
| Pullover | Shirt | 83 |
| Shirt | Coat | 80 |
| Shirt | Pullover | 67 |

- **Kelas tersulit adalah Shirt**: hanya 648 dari 1.000 yang benar. Kelas ini tertukar dengan hampir semua pakaian atasan.
- **Kelas termudah adalah Sandal** (977 benar) dan **Trouser** (968 benar), karena bentuknya khas.
- **Sepatu tertukar dengan sesama sepatu**: 35 *ankle boot* ditebak *sneaker*, dan 29 *sneaker* ditebak *sandal*. Tidak ada *sneaker* yang
  ditebak sebagai pakaian.

Pakaian seperti ini memang bisa tampak mirip, dan itu membuat kita bertanya: apakah labelnya membingungkan? Bisakah dikembangkan? Confusion matrix
membantu memeriksa secara visual apakah kesalahan model masuk akal.

Confusion matrix adalah salah satu cara paling kuat untuk memvisualisasikan prediksi model klasifikasi. Untuk metrik klasifikasi yang lebih banyak,
lihat dokumentasi `torchmetrics`.

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan.

Kode ini melatih model terlebih dahulu, jadi perlu waktu sebelum hasil akhirnya muncul.

```python
import requests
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
```

## Ringkasan

- Buat confusion matrix dengan `torchmetrics.ConfusionMatrix` dan plot dengan `mlxtend.plotting.plot_confusion_matrix`.
- Bandingkan `y_pred_tensor` dengan `test_data.targets`.
- Diagonal gelap berarti prediksi benar. Nilai di luar diagonal menunjukkan kelas yang sering tertukar.
