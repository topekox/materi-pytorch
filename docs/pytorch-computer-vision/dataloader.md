# DataLoader

## Learning objectives

- Membuat `DataLoader` untuk data latih dan data uji.
- Memeriksa jumlah batch dan bentuk satu batch.
- Mengambil dan memvisualisasikan satu sampel dari batch.

## Membuat DataLoader

```python
from torch.utils.data import DataLoader

# Hyperparameter batch size
BATCH_SIZE = 32

# Ubah dataset menjadi iterable (batch)
train_dataloader = DataLoader(dataset=train_data,
                              batch_size=BATCH_SIZE,
                              shuffle=True)

test_dataloader = DataLoader(dataset=test_data,
                             batch_size=BATCH_SIZE,
                             shuffle=False)  # data uji tidak diacak
```

Prinsip menyiapkan `DataLoader` sama untuk gambar, teks, maupun audio. Penulisan hyperparameter dengan huruf kapital
(`BATCH_SIZE`) umum dijumpai.

Parameter utama `DataLoader` yang kita pakai:

- `dataset`: dataset yang akan dibatch.
- `batch_size`: jumlah sampel per batch. Bawaannya 1 (satu gambar per batch).
- `shuffle`: diacak atau tidak.

Parameter lain, misalnya `num_workers` (jumlah core CPU untuk memuat data; umumnya makin tinggi makin baik), `drop_last`
(membuang batch terakhir bila tidak penuh), dan `pin_memory`, bisa dibiarkan bawaan. Bacalah dokumentasi
`torch.utils.data` sekitar 10 menit karena semua masalah PyTorch melibatkan data.

Atribut lain dapat dilihat dengan menekan tab setelah `train_dataloader.`, misalnya `batch_size` dan `dataset`.

## Memeriksa DataLoader

```python
print(f"Length of train dataloader: {len(train_dataloader)} batches of {BATCH_SIZE}")
print(f"Length of test dataloader: {len(test_dataloader)} batches of {BATCH_SIZE}")
```

```text title="Output"
Length of train dataloader: 1875 batches of 32
Length of test dataloader: 313 batches of 32
```

60.000 ÷ 32 = 1875. Untuk data uji, 10.000 ÷ 32 dibulatkan ke atas menjadi 313, jadi batch terakhirnya tidak berisi 32
sampel (karena 32 tidak habis membagi 10.000). Itu tidak masalah. Model kini melihat **1875 batch berisi 32 gambar**,
bukan satu batch berisi 60.000 gambar. Jika batch size diubah, jumlah batch ikut berubah: batch size 128 menghasilkan 469
batch, dan batch size 1 menghasilkan 60.000 batch.

## Bentuk satu batch

Ubah `DataLoader` menjadi iterator dengan `iter()`, lalu ambil batch berikutnya dengan `next()`:

```python
train_features_batch, train_labels_batch = next(iter(train_dataloader))
train_features_batch.shape, train_labels_batch.shape
```

```text title="Output"
(torch.Size([32, 1, 28, 28]), torch.Size([32]))
```

Satu batch berisi 32 sampel: `[batch size, color channels, tinggi, lebar]`, serta 32 label. Ini mirip dengan bentuk input dan
output yang sudah kita bahas, hanya saja dalam bentuk color channels first. Jika gambarnya lebih besar, dimensi tinggi dan
lebar yang berubah. Jika gambarnya berwarna, dimensi channel yang berubah. Prinsipnya sama: data dipecah menjadi batch agar
bisa diteruskan ke model.

![DataLoader membagi FashionMNIST menjadi 1875 batch berisi 32 gambar beserta labelnya](../assets/images/fashion-mnist-batch.svg)

Hubungan gambar ini dengan kode di atas:

- Kotak kiri adalah `train_data`, dan kotak-kotak kanan adalah isi `train_dataloader`. Jumlahnya `len(train_dataloader)`, yaitu 1875.
- `next(iter(train_dataloader))` mengambil **satu** kotak: 32 gambar menjadi `train_features_batch`, dan 32 label menjadi
  `train_labels_batch`.
- Susunan gambar di tiap batch pada ilustrasi ini hanya contoh, karena data latih diacak.

## Satu sampel dari batch

```python
torch.manual_seed(42)
random_idx = torch.randint(0, len(train_features_batch), size=[1]).item()
img, label = train_features_batch[random_idx], train_labels_batch[random_idx]

plt.imshow(img.squeeze(), cmap="gray")
plt.title(class_names[label])
plt.axis(False)
print(f"Image size: {img.shape}")
print(f"Label: {label}, label size: {label.shape}")
```

```text title="Output"
Image size: torch.Size([1, 28, 28])
Label: 7, label size: torch.Size([])
```

![Contoh output: satu sampel dari batch, gambar Sneaker grayscale](../assets/images/fashion-mnist-sampel-batch.png)

Bentuk satu gambar adalah `[1, 28, 28]`: color channels, tinggi, lebar, **tanpa** dimensi batch. Labelnya hanya satu
bilangan bulat sehingga ukurannya `torch.Size([])`. Gambar dan nilai label yang tercetak bergantung pada seed dan
`DataLoader` yang diacak, jadi bisa berbeda di lingkunganmu. Ulangi dengan seed lain untuk melihat lebih banyak sampel
dan makin mengenal datanya.

Sekarang data sudah dalam bentuk `DataLoader` dan siap diteruskan ke model. Kita belum punya model, jadi sub-bab berikutnya
membangun *model baseline*.

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan.

```python
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor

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

print(f"Length of train dataloader: {len(train_dataloader)} batches of {BATCH_SIZE}")
print(f"Length of test dataloader: {len(test_dataloader)} batches of {BATCH_SIZE}")

train_features_batch, train_labels_batch = next(iter(train_dataloader))
train_features_batch.shape, train_labels_batch.shape

torch.manual_seed(42)
random_idx = torch.randint(0, len(train_features_batch), size=[1]).item()
img, label = train_features_batch[random_idx], train_labels_batch[random_idx]

plt.imshow(img.squeeze(), cmap="gray")
plt.title(class_names[label])
plt.axis(False)
print(f"Image size: {img.shape}")
print(f"Label: {label}, label size: {label.shape}")
plt.show()
```

## Ringkasan

- `DataLoader(dataset, batch_size=32, shuffle=...)` membuat batch dari dataset.
- Data latih memiliki 1875 batch dan data uji 313 batch (batch size 32).
- Satu batch berbentuk `[32, 1, 28, 28]` dengan label `[32]`.
- `next(iter(dataloader))` mengambil satu batch untuk diperiksa.
