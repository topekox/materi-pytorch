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

## Contoh untuk pemula: memperbarui sekali per batch

Bayangkan kamu berlatih 60.000 soal:

- **Sekali per epoch:** kamu mengerjakan semua soal dulu, baru melihat kunci jawaban. Kamu hanya punya **satu** kesempatan
  memperbaiki cara mengerjakan.
- **Sekali per batch:** setiap selesai 32 soal, kamu melihat kunci jawaban dan memperbaiki caramu. Soal berikutnya dikerjakan
  dengan cara yang sudah diperbaiki.

Di sini soal adalah gambar, kunci jawaban adalah label, dan memperbaiki cara adalah `optimizer.step()`.

| | Sekali per epoch | Sekali per batch (32 gambar) |
| --- | --- | --- |
| Pembaruan dalam 1 epoch | 1 | 60.000 ÷ 32 = 1.875 |
| Pembaruan dalam 3 epoch | 3 | 5.625 |

### Contoh dengan angka kecil

Misalkan hanya ada empat data dengan pola `y = 2 × x`. Model punya satu bobot `w` yang dimulai dari 0, dan jawaban yang benar adalah
`w = 2`. Dengan `batch_size=2`, empat data itu menjadi dua batch:

```python
import torch

X = torch.tensor([1., 2., 3., 4.])
y = torch.tensor([2., 4., 6., 8.])   # polanya y = 2 * x

w = torch.tensor(0., requires_grad=True)   # bobot awal
optimizer_contoh = torch.optim.SGD([w], lr=0.01)

batch_size = 2
for i in range(0, len(X), batch_size):
    X_batch, y_batch = X[i:i+batch_size], y[i:i+batch_size]

    loss = ((w * X_batch - y_batch) ** 2).mean()   # loss untuk batch ini saja
    optimizer_contoh.zero_grad()
    loss.backward()
    optimizer_contoh.step()                        # w berubah di sini

    print(f"Batch {i // batch_size}: w = {w.item():.3f}")
```

```text title="Output"
Batch 0: w = 0.100
Batch 1: w = 0.575
```

!!! warning "Jangan memakai nama `optimizer` di contoh ini"
    Contoh ini sengaja memakai nama `optimizer_contoh`. Jika dinamai `optimizer`, ia menimpa optimizer milik `model_0` dari sub-bab
    sebelumnya. Training loop di bawah tetap berjalan tanpa error, tetapi yang diperbarui adalah `w`, bukan `model_0`. Tandanya: loss
    sama persis di setiap epoch dan akurasinya sekitar 10%, setara menebak asal.

Yang terjadi:

1. **Batch 0** (data 1 dan 2): gradiennya -10, jadi `w` = 0 - 0,01 × (-10) = **0,1**.
2. **Batch 1** (data 3 dan 4): prediksi dihitung dengan `w` yang **baru**, yaitu 0,1. Gradiennya -47,5, jadi `w` = 0,1 - 0,01 × (-47,5)
   = **0,575**.

Sekarang ubah menjadi `batch_size = 4`, sehingga semua data masuk sekaligus. Dalam satu epoch `w` hanya berubah satu kali:

```text title="Output"
Batch 0: w = 0.300
```

Dengan data dan jumlah epoch yang sama, dua pembaruan membawa `w` lebih dekat ke 2 (0,575) daripada satu pembaruan (0,3).

![Dengan batch_size 2 bobot w diperbarui dua kali menjadi 0,575, dengan batch_size 4 hanya sekali menjadi 0,3](../assets/images/training-loop-batch-bobot.svg)

!!! note "Batch kecil tidak selalu lebih baik"
    Setiap batch hanya mewakili sebagian data, jadi arah perbaikannya bisa sedikit meleset. Batch yang terlalu kecil juga bisa membuat
    training lebih lama. Ukuran 32 adalah titik awal yang umum.

## Rencana

1. Loop melalui epoch.
2. Loop melalui batch data latih, lakukan langkah training, dan hitung **loss latih per batch**.
3. Loop melalui batch data uji, lakukan langkah testing, dan hitung **loss uji per batch**.
4. Cetak hasilnya.
5. Ukur waktunya.

Model dilatih dan dievaluasi dalam satu loop yang sama.

![Loop epoch berisi loop batch latih dengan lima langkah training, lalu loop batch uji tanpa optimizer](../assets/images/training-loop-batch.svg)

- **Kotak biru** adalah loop epoch. Di dalamnya ada dua loop batch yang berjalan bergantian: training (hijau), lalu testing (oranye).
- **Kotak kuning** adalah `optimizer.step()`. Letaknya di dalam loop batch latih, jadi bobot diperbarui 1.875 kali per epoch.
- Loss dirata-ratakan **setelah** loop batch selesai, bukan di dalamnya.
- Data uji berisi 10.000 gambar, jadi ada 313 batch: 312 batch penuh dan satu batch terakhir berisi 16 gambar.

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

Contoh hasil saat dijalankan di Google Colab dengan CPU:

```text title="Output"
100%|██████████| 3/3 [00:27<00:00,  9.18s/it]
Epoch: 0
---------
Looked at 0/60000 samples
Looked at 12800/60000 samples
Looked at 25600/60000 samples
Looked at 38400/60000 samples
Looked at 51200/60000 samples
Train loss: 0.59039 | Test loss: 0.50954, Test acc: 82.04
Epoch: 1
---------
Looked at 0/60000 samples
Looked at 12800/60000 samples
Looked at 25600/60000 samples
Looked at 38400/60000 samples
Looked at 51200/60000 samples
Train loss: 0.47633 | Test loss: 0.47989, Test acc: 83.20
Epoch: 2
---------
Looked at 0/60000 samples
Looked at 12800/60000 samples
Looked at 25600/60000 samples
Looked at 38400/60000 samples
Looked at 51200/60000 samples
Train loss: 0.45503 | Test loss: 0.47664, Test acc: 83.43
Train time on cpu: 27.858263 seconds
```

Jumlah angka di belakang koma dan panjang garis pemisahnya sedikit berbeda dari kode di atas karena format cetak di notebook-nya
berbeda. Nilai loss, akurasi, dan waktumu juga bisa sedikit berbeda.

Baris pertama adalah progress bar `tqdm`. Di Colab, bagian balok tampil sebagai batang berwarna yang terisi selama training:

| Bagian | Artinya |
| --- | --- |
| `100%` dan balok | semua epoch sudah selesai |
| `3/3` | 3 dari 3 epoch, karena yang dibungkus `tqdm` adalah `range(epochs)` |
| `00:27` | waktu yang sudah berjalan: 27 detik |
| `00:00` | perkiraan sisa waktu: 0 detik |
| `9.18s/it` | rata-rata 9,18 detik per iterasi, di sini per epoch |

Loss turun dan akurasi uji naik di setiap epoch. Itu tanda bahwa model memang belajar.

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
