# Visualisasi Gambar

## Learning objectives

- Menampilkan gambar dari dataset dengan `matplotlib`.
- Memahami error bentuk karena urutan dimensi color channels.
- Mengamati sampel acak untuk "menjadi satu dengan data".

## Bentuk input dan output

FashionMNIST berisi gambar grayscale 28 × 28 berupa kaus, celana, pullover, gaun, mantel, sandal, kemeja, sneaker, tas,
dan sepatu bot pergelangan. Kita ingin membangun model computer vision yang mengklasifikasikan jenis pakaian dari representasi
numeriknya.

- **Input**: gambar 28 × 28 grayscale sebagai tensor.
- **Output**: sepuluh nilai, satu per jenis pakaian.
- Bentuk input memakai **color channels first**, jadi `[batch, 1, 28, 28]` (`NCHW`), dengan batch size yang bisa kita tentukan.
  Jika memakai pustaka lain, mungkin dibutuhkan color channels last.

Menjadi satu dengan data berarti memeriksa bentuk input dan output, jumlah sampel, dan tampilannya. Kita visualisasikan.

## Satu gambar

```python
import matplotlib.pyplot as plt

image, label = train_data[0]
print(f"Image shape: {image.shape}")
plt.imshow(image)
```

```text title="Output"
Image shape: torch.Size([1, 28, 28])
```

Lalu `plt.imshow(image)` menghasilkan error, mirip:

```text
TypeError: Invalid shape (1, 28, 28) for image data
```

Ini salah satu error paling umum di machine learning: **bentuk tensor tidak sesuai harapan**. Matplotlib mengharapkan
gambar tanpa dimensi channel (khusus grayscale, hanya tinggi dan lebar), atau dengan color channel di **akhir**. Sedangkan
data kita color channels first. Untuk grayscale, kita buang dimensi tunggal itu dengan `squeeze()`:

```python
plt.imshow(image.squeeze())
plt.title(label);
```

![Output: sepatu bot pergelangan dengan peta warna bawaan Matplotlib dan judul 9](../assets/images/fashion-mnist-ankle-boot.png)

Gambar sepatu bot pergelangan muncul (agak kasar karena hanya 28 × 28 piksel), dengan judul `9`. Agar gambar tampil
grayscale, ubah *color map*:

```python
plt.imshow(image.squeeze(), cmap="gray")
plt.title(class_names[label])
plt.axis(False);
```

![Output: sepatu bot pergelangan dalam grayscale dengan judul Ankle boot](../assets/images/fashion-mnist-ankle-boot-gray.png)

Di Matplotlib, parameter untuk mengubah warna adalah `cmap` (*color map*). `plt.axis(False)` menghilangkan sumbu.

## Banyak sampel acak

Salah satu kebiasaan yang bagus untuk semua jenis data (teks, gambar, audio) adalah melihat banyak sampel acak di awal.

```python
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
```

![Output: 16 sampel acak FashionMNIST dalam grid 4 × 4 beserta nama kelasnya](../assets/images/fashion-mnist-sampel-acak.png)

- `torch.randint(0, len(train_data), size=[1])` menghasilkan indeks acak antara 0 dan 60.000. Dengan `manual_seed`, indeksnya
  sama setiap kali. Hapus seed jika ingin gambar yang berbeda tiap kali.
- `fig.add_subplot(rows, cols, i)` menambahkan subplot pada grid 4 × 4.
- Visualisasi biasanya butuh beberapa kali coba-coba.

## Pengamatan

Setelah melihat beberapa kumpulan sampel:

- **Pullover** dan **shirt** tampak mirip. Apakah itu akan membingungkan model nanti?
- Ada kelas **T-shirt/top** dan **Shirt** sekaligus. Apa bedanya? Beberapa "top" bahkan menyerupai gaun.
- Beberapa gambar, misalnya tas, hanya tampak seperti persegi panjang yang melengkung dan sulit dikenali.

Jika kita sendiri bingung melihat sampel dan labelnya, model kemungkinan juga akan bingung. Bisakah kita menulis program berbasis
aturan, misalnya "persegi panjang dengan gesper di tengah kemungkinan tas"? Mungkin bisa, tetapi lebih baik membuat
algoritma machine learning yang menemukan pola sendiri dari data. Itu yang akan kita lakukan.

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan.

```python
import matplotlib.pyplot as plt
import torch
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

image, label = train_data[0]
print(f"Image shape: {image.shape}")

# plt.imshow(image) memunculkan error bentuk, jadi pakai squeeze()
plt.imshow(image.squeeze())
plt.title(label);
plt.show()

plt.imshow(image.squeeze(), cmap="gray")
plt.title(class_names[label])
plt.axis(False);
plt.show()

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
```

## Ringkasan

- Gambar `[1, 28, 28]` perlu `squeeze()` agar bisa ditampilkan Matplotlib, karena Matplotlib mengharapkan tanpa channel atau channel di akhir.
- `cmap="gray"` menampilkan grayscale.
- Melihat sampel acak membantu memahami data, termasuk kelas yang mirip dan membingungkan.
