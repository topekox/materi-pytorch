# Prediksi Acak

## Learning objectives

- Menulis fungsi `make_predictions` untuk memprediksi sampel data.
- Mengambil sampel acak dari data uji.
- Mengubah probabilitas prediksi menjadi label.

Salah satu langkah favorit setelah melatih model: **membuat dan mengevaluasi prediksi acak dengan model terbaik**. Ikuti motto data explorer:
*visualize, visualize, visualize*. Selain itu, waktu training bergantung pada perangkat keras. Jika kamu menjalankan ulang seluruh sel (*Run all*),
angka waktunya bisa berbeda dari sebelumnya.

## Fungsi `make_predictions`

```python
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
```

- Model diletakkan di mode evaluasi dan prediksi dilakukan dalam `inference_mode()`.
- Sampel berupa satu gambar `[1, 28, 28]`, jadi kita tambahkan dimensi batch dan pindahkan ke device yang sama dengan model.
- Keluaran model adalah **logit**. Untuk masalah multiclass, logit diubah menjadi probabilitas dengan **softmax**.
- Hasilnya dipindahkan ke CPU (matplotlib tidak bisa memakai data di GPU) dan ditambahkan ke list. Di akhir, `torch.stack` menggabungkan semuanya
  menjadi satu tensor.
- Ini hanya salah satu cara membuat prediksi dan memvisualisasikannya.

## Sampel acak dari data uji

```python
import random
random.seed(42)

test_samples = []
test_labels = []
for sample, label in random.sample(list(test_data), k=9):
    test_samples.append(sample)
    test_labels.append(label)

# Bentuk sampel pertama
test_samples[0].shape
```

```text title="Output"
torch.Size([1, 28, 28])
```

Perhatikan bahwa kita memakai `test_data` (dataset), bukan `test_dataloader`. Setiap elemen dataset adalah tuple `(gambar, label)`; label
berupa bilangan bulat. Kita ambil sembilan sampel (jumlah ini bebas, tetapi sembilan cocok untuk grafik 3 × 3 nanti), dan label aslinya disimpan
agar prediksi bisa dibandingkan dengan kebenarannya.

Untuk melihat satu sampel:

```python
plt.imshow(test_samples[0].squeeze(), cmap="gray")
plt.title(class_names[test_labels[0]]);
```

![Output: sampel pertama berupa sandal berhak tinggi dengan judul Sandal](../assets/images/output-prediksi-acak-sampel.png)

Hasilnya gambar sampel pertama (sandal berhak tinggi), dengan judul nama kelasnya dari `class_names`, yaitu `Sandal`. Seed 42 membuat sampel
yang terambil sama denganmu. Hapus seed jika ingin benar-benar acak.

## Membuat prediksi

```python
pred_probs = make_predictions(model=model_2,
                              data=test_samples)

# Dua probabilitas prediksi pertama
pred_probs[:2]
```

```text title="Output"
tensor([[7.1264e-08, 2.5716e-08, 3.8122e-08, 2.8871e-07, 7.6286e-09, 9.9988e-01,
         1.2438e-07, 1.5974e-05, 4.2069e-05, 6.4047e-05],
        [8.4896e-02, 4.5825e-01, 4.0531e-03, 2.4495e-01, 9.0278e-02, 1.5111e-04,
         1.1550e-01, 9.2999e-04, 8.7805e-04, 1.1510e-04]])
```

Ini memberi sepuluh probabilitas (satu per kelas) untuk tiap sampel. Isi angkanya bergantung pada model yang dilatih, jadi angkamu bisa
berbeda. Output ini berasal dari Google Colab.

Angka seperti `9.9988e-01` adalah notasi ilmiah: 9,9988 × 10⁻¹ = 0,99988. Cara membacanya:

| Sampel | Probabilitas terbesar | Indeks | Kelas | Artinya |
| --- | --- | --- | --- | --- |
| Pertama | `9.9988e-01` = 99,99% | 5 | Sandal | model sangat yakin |
| Kedua | `4.5825e-01` = 45,83% | 1 | Trouser | model ragu, karena Dress (indeks 3) juga mendapat 24,50% |

??? question "Masih bingung membaca hasilnya? Bayangkan soal pilihan ganda"
    Bayangkan model sedang menjawab soal pilihan ganda dengan 10 pilihan. Model tidak langsung menjawab "ini Sandal", tetapi membagi
    **100% keyakinannya** ke 10 pilihan itu.

    `pred_probs[:2]` artinya "tampilkan hasil untuk 2 gambar pertama". Satu kelompok `[...]` di dalamnya adalah satu gambar, berisi 10
    angka. Barisnya terpotong dua hanya karena terlalu panjang.

    **1. Posisi angka menentukan kelasnya.** Urutannya selalu sama dengan `class_names`, dimulai dari 0. Ini kedua gambar tadi setelah
    diubah ke persen (dibulatkan):

    | Posisi | Kelas | Gambar 1 | Gambar 2 |
    |---|---|---|---|
    | 0 | T-shirt/top | 0,00% | 8,49% |
    | 1 | Trouser | 0,00% | **45,83%** |
    | 2 | Pullover | 0,00% | 0,41% |
    | 3 | Dress | 0,00% | 24,50% |
    | 4 | Coat | 0,00% | 9,03% |
    | 5 | Sandal | **99,99%** | 0,02% |
    | 6 | Shirt | 0,00% | 11,55% |
    | 7 | Sneaker | 0,00% | 0,09% |
    | 8 | Bag | 0,00% | 0,09% |
    | 9 | Ankle boot | 0,01% | 0,01% |

    Setiap kolom berjumlah sekitar 100%.

    **2. Cari angka terbesar.**

    - **Gambar 1**: terbesar di posisi 5, jadi tebakannya **Sandal**. Model sangat yakin.
    - **Gambar 2**: terbesar di posisi 1, jadi tebakannya **Trouser**. Model ragu, karena keyakinannya terbagi ke Dress, Shirt, dan
      lainnya.

    Di bagian berikutnya, `argmax` melakukan langkah ini secara otomatis.

    **3. Cara membaca `e-01`.** Angka setelah `e-` menunjukkan berapa kali koma digeser ke **kiri**:

    | Tertulis | Geser koma | Nilai | Persen |
    |---|---|---|---|
    | `9.9988e-01` | 1 kali | 0,99988 | 99,99% |
    | `8.4896e-02` | 2 kali | 0,084896 | 8,49% |
    | `7.1264e-08` | 8 kali | 0,000000071264 | hampir 0% |

    Jadi jangan hanya melihat angka depannya. `7.1264e-08` tampak besar, padahal hampir nol. **Lihat dulu bagian `e`-nya**: `e-01` berarti
    10% ke atas, sedangkan `e-05` ke bawah praktis nol.

    **4. Posisi = indeks label.** Posisi angka adalah indeks label, sedangkan isinya adalah seberapa yakin model pada label itu. Untuk
    gambar 1:

    ```text
    pred_probs[0]            → 10 probabilitas untuk gambar 1
    pred_probs[0].argmax()   → 5, indeks dengan probabilitas terbesar
    class_names[5]           → 'Sandal', nama labelnya
    ```

    Awas tertukar: di `pred_probs[0]`, angka `0` adalah **nomor gambar**. Indeks label adalah posisi angka **di dalam** gambar itu.

    Nanti `pred_classes` berisi indeks label hasil **tebakan**, satu untuk tiap gambar, sedangkan `test_labels` berisi indeks label yang
    **asli**. Karena formatnya sama, keduanya bisa langsung dibandingkan.

    **Coba sendiri.** Misalkan hasil untuk satu gambar seperti ini (angka contoh). Kelas apa tebakannya, dan seberapa yakin modelnya?

    ```text
    [1.0e-03, 2.0e-03, 5.0e-02, 1.0e-03, 4.0e-02, 1.0e-03, 2.0e-03, 1.0e-03, 9.0e-01, 2.0e-03]
    ```

    ??? success "Jawaban"
        **Bag**, dengan keyakinan 90%. Hanya ada satu angka `e-01`, yaitu `9.0e-01` = 0,90. Posisinya 8 (ingat, mulai dari 0), dan
        posisi 8 adalah Bag.

Mengambil sampel acak dari data uji lalu memprediksinya berkali-kali adalah kebiasaan yang bagus untuk memahami apa yang dilakukan model. Bukan hanya
di awal masalah kita harus "menyatu dengan data"; setelah training pun kita perlu menyatu dengan prediksi model pada data.

## Probabilitas menjadi label

Label asli (`test_labels`) berupa bilangan bulat, jadi kita tidak bisa membandingkannya langsung dengan probabilitas. Ubah probabilitas menjadi label dengan
`argmax`, yaitu indeks dari probabilitas terbesar:

```python
pred_classes = pred_probs.argmax(dim=1)
pred_classes
```

```text title="Output"
tensor([5, 1, 7, 4, 3, 0, 4, 7, 1])
```

Hasilnya tensor berisi sembilan label kelas, dalam format yang sama dengan `test_labels`. Dua label pertama, 5 (Sandal) dan 1 (Trouser),
adalah indeks probabilitas terbesar pada tabel di atas. Untuk sampel pertama, tebakannya benar: label aslinya memang `Sandal`.

??? question "Bagaimana probabilitas menjadi label? Bayangkan memilih juara"
    Bayangkan lomba dengan 10 peserta, dan setiap peserta punya nilai. Kita tidak perlu mengingat semua nilainya, cukup tahu **nomor
    peserta yang nilainya tertinggi**. Itulah tugas `argmax`.

    **1. `argmax` memberi posisi, bukan nilainya.** Contoh dengan 3 kelas (angka contoh):

    ```text
    posisi:         0    1    2
    probabilitas:  0.1  0.7  0.2

    max    → 0.7    nilai terbesar
    argmax → 1      posisi nilai terbesar
    ```

    Kita memakai posisinya karena posisi itu adalah **indeks label**.

    **2. Mengapa `dim=1`?** `pred_probs` berbentuk `[9, 10]`: 9 baris (gambar) dan 10 kolom (kelas). `dim=1` berarti mencari yang
    terbesar **di antara kelas**, untuk setiap gambar. Contoh kecil dengan 2 gambar dan 3 kelas:

    ```text
                kelas 0  kelas 1  kelas 2
    gambar 1      0.1      0.7      0.2     → terbesar di kelas 1
    gambar 2      0.6      0.3      0.1     → terbesar di kelas 0

    argmax(dim=1) → [1, 0]      satu label untuk tiap gambar
    argmax(dim=0) → [1, 0, 0]   satu angka untuk tiap kelas, bukan ini yang kita cari
    ```

    Jadi bentuknya berubah dari `[9, 10]` menjadi `[9]`: dari 10 angka per gambar menjadi 1 label per gambar.

    **3. Membaca hasilnya.** Cocokkan setiap angka di `pred_classes` dengan `class_names`:

    | Gambar | `pred_classes` | Tebakan model |
    |---|---|---|
    | 1 | 5 | Sandal |
    | 2 | 1 | Trouser |
    | 3 | 7 | Sneaker |
    | 4 | 4 | Coat |
    | 5 | 3 | Dress |
    | 6 | 0 | T-shirt/top |
    | 7 | 4 | Coat |
    | 8 | 7 | Sneaker |
    | 9 | 1 | Trouser |

    Python juga bisa menerjemahkannya sekaligus:

    ```python
    [class_names[i] for i in pred_classes]
    ```

    **4. Yang hilang setelah `argmax`.** Tingkat keyakinannya tidak ikut tersimpan. Gambar 1 (yakin 99,99%) dan gambar 2 (hanya 45,83%)
    sama-sama menjadi satu angka. Jika ingin tahu seberapa yakin modelnya, lihat kembali `pred_probs`. Tabel di atas juga baru berisi
    **tebakan**, jadi belum tentu benar sebelum dibandingkan dengan `test_labels`.

    **Coba sendiri.** Apa hasil `argmax(dim=1)` untuk 3 gambar dan 3 kelas ini?

    ```text
    [[0.2, 0.1, 0.7],
     [0.1, 0.8, 0.1],
     [0.5, 0.3, 0.2]]
    ```

    ??? success "Jawaban"
        `[2, 1, 0]`. Di baris pertama yang terbesar 0.7 (posisi 2), di baris kedua 0.8 (posisi 1), dan di baris ketiga 0.5 (posisi 0).

Sub-bab berikutnya memplot prediksi dan label asli untuk dibandingkan.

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

plt.imshow(test_samples[0].squeeze(), cmap="gray")
plt.title(class_names[test_labels[0]]);
plt.show()

pred_probs = make_predictions(model=model_2,
                              data=test_samples)

# Dua probabilitas prediksi pertama
pred_probs[:2]

pred_classes = pred_probs.argmax(dim=1)
pred_classes
```

## Ringkasan

- `make_predictions` mengubah logit menjadi probabilitas dengan softmax, dan memindahkan hasilnya ke CPU.
- Ambil sampel acak dari `test_data` beserta label aslinya.
- `argmax(dim=1)` mengubah probabilitas prediksi menjadi label kelas.
