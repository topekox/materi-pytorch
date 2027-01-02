# Forward Pass dengan Data Dummy

## Learning objectives

- Melewatkan tensor dummy ke seluruh model CNN.
- Melacak bentuk tensor di setiap blok.
- Menghitung `in_features` layer classifier dengan trik mencetak bentuk.

Kita sudah mereplikasi arsitektur TinyVGG: layer input, layer konvolusi, aktivasi, pooling, dan layer output. Sekarang kita lihat apa yang
terjadi ketika data melewati seluruh model. Praktik yang umum: replikasi model yang kamu temukan, lalu uji dengan data sendiri. Kita mulai
dari data dummy untuk memastikan modelnya jalan.

![Gambar dummy [1, 28, 28] melewati unsqueeze, dua blok konvolusi, Flatten, dan Linear sampai menjadi [1, 10], beserta alasan in_features harus 490](../assets/images/forward-dummy.svg)

## Tensor dummy

Gambar FashionMNIST berbentuk `[1, 28, 28]`. Kita buat tensor acak dengan bentuk yang sama:

```python
rand_image_tensor = torch.randn(size=(1, 28, 28))
rand_image_tensor.shape
```

```text title="Output"
torch.Size([1, 28, 28])
```

Kita hanya ingin menguji bentuk input dan output: apakah tensor acak ini bisa melewati seluruh model?

## Tiga error umum

Mencoba `model_2(rand_image_tensor)` langsung akan menimbulkan error, dan ini sekaligus contoh tiga masalah terbesar deep learning:

1. **Shape mismatch**: model mengharapkan empat dimensi, tensor kita tiga. Solusi: `unsqueeze(dim=0)` untuk menambah dimensi batch.
   (Versi PyTorch yang lebih baru mungkin tidak memunculkan error ini.)
2. **Device mismatch**: model ada di GPU, tensor di CPU. Solusi: `.to(device)`.
3. **Data type mismatch** (dtype) adalah yang ketiga, yang tidak muncul di sini.

```python
model_2(rand_image_tensor.unsqueeze(dim=0).to(device))
```

Setelah dua perbaikan, muncul error baru: `mat1 and mat2 shapes cannot be multiplied (1x490 and 0x10)`. Itu terjadi di layer linear classifier karena nilai
`in_features` sementara kita (`hidden_units * 0`) salah. Tetapi, berkat pencetakan bentuk di `forward`, kita bisa melihat bentuk sebelum
error tersebut.

## Trik menghitung `in_features`

Saya mereplikasi model sebisanya dengan informasi yang ada, tetapi sering tidak tahu bentuk keluaran sebelum layer terakhir. Triknya:
**lewatkan tensor dummy dengan bentuk data aslimu, lalu cetak bentuk di setiap langkah `forward`.**

Bentuk yang tercetak:

```text title="Output"
torch.Size([1, 10, 14, 14])
torch.Size([1, 10, 7, 7])
```

- Setelah `conv_block_1`: `[1, 10, 14, 14]`. 10 karena `out_channels=10`, dan 28 × 28 menjadi 14 × 14 oleh max pool.
- Setelah `conv_block_2`: `[1, 10, 7, 7]`. Dimampatkan lagi menjadi 7 × 7.

Keluaran blok kedua masuk ke classifier: terlebih dahulu `nn.Flatten()`, lalu `nn.Linear`. Layer linear mengharapkan **hasil flatten**
sebagai `in_features`. Jika kita ratakan `[1, 10, 7, 7]`, kita mendapat `10 × 7 × 7 = 490` fitur. (Pesan error tadi menyebut
`1x490 and 0x10`: dimensi dalamnya, 490 dan 0, tidak cocok. Perkalian matriks mensyaratkan dimensi dalam yang sama.)

Maka, `in_features` yang benar adalah `hidden_units * 7 * 7`:

```python
self.classifier = nn.Sequential(
    nn.Flatten(),
    nn.Linear(in_features=hidden_units * 7 * 7,  # hasil bentuk blok 2: 10 x 7 x 7
              out_features=output_shape)
)
```

Angka 7 × 7 berasal dari bentuk keluaran `conv_block_2`. Menghitungnya di muka agak sulit. Kamu bisa menghitungnya dengan tangan memakai rumus
tinggi/lebar keluaran dari dokumentasi `nn.Conv2d` (menggabungkan semua parameter), tetapi saya lebih suka menulis kode untuk
menghitungnya. *If in doubt, code it out.*

Setelah memperbaikinya dan menjalankan ulang pembuatan model, lewatkan lagi gambarnya:

```python
# Lewatkan gambar melalui model
model_2(rand_image_tensor.unsqueeze(dim=0).to(device))
```

```text title="Output"
torch.Size([1, 10, 14, 14])
torch.Size([1, 10, 7, 7])
torch.Size([1, 10])
tensor([[ 0.0366, -0.0940,  0.0686, -0.0485,  0.0068,  0.0290,  0.0132,  0.0084,
         -0.0030, -0.0185]], device='cuda:0', grad_fn=<AddmmBackward0>)
```

Tiga baris pertama selalu sama. Sepuluh angka di bawahnya berasal dari bobot dan gambar yang masih acak, jadi nilainya bisa berbeda di
komputermu dan belum berarti apa-apa.

Bentuk keluaran classifier adalah `[1, 10]`: satu nilai untuk setiap kelas. Sama seperti situs CNN Explainer yang punya 10 keluaran, kebetulan kita
juga punya 10 kelas. Angka ini bisa berapa pun (100, 30, 3) bergantung pada jumlah kelas.

Sebagai pembanding, ini gambar asli dari FashionMNIST. `image` adalah sampel pertama data latih (`image, label = train_data[0]`) dari
sub-bab [Visualisasi Gambar](visualisasi-gambar.md):

```python
image.shape
```

```text title="Output"
torch.Size([1, 28, 28])
```

```python
plt.imshow(image.squeeze(), cmap="gray");
```

![Output: gambar sepatu bot pergelangan 28 × 28 piksel dalam grayscale](../assets/images/forward-dummy-gambar-asli.png)

Bentuknya sama dengan `rand_image_tensor`, yaitu `[1, 28, 28]`. Karena itu, tensor acak tadi bisa mewakili gambar asli untuk menguji
bentuk. `squeeze()` membuang dimensi channel, sebab `plt.imshow` memerlukan `[28, 28]` untuk gambar grayscale.

Kita sudah mengetahui bentuk input dan output tiap layer. Setelah ini, kita lewatkan data sungguhan dan latih dengan `train_step` dan
`test_step`.

!!! tip "Pencetakan bentuk di forward"
    Pencetakan `x.shape` di `forward` hanya alat bantu debugging. Setelah `in_features` benar dan modelnya berjalan, hapus baris-baris
    `print` tersebut agar training tidak membanjiri output.

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan.

```python
import matplotlib.pyplot as plt
import torch
from torch import nn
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
        print(x.shape)        # untuk melacak bentuk
        x = self.conv_block_2(x)
        print(x.shape)
        x = self.classifier(x)
        print(x.shape)
        return x

torch.manual_seed(42)
model_2 = FashionMNISTModelV2(input_shape=1,     # jumlah color channel gambar kita (grayscale = 1)
                              hidden_units=10,   # sama seperti TinyVGG
                              output_shape=len(class_names)).to(device)

rand_image_tensor = torch.randn(size=(1, 28, 28))
rand_image_tensor.shape

model_2(rand_image_tensor.unsqueeze(dim=0).to(device))

# Gambar asli sebagai pembanding
image, label = train_data[0]
image.shape

plt.imshow(image.squeeze(), cmap="gray");
```

## Ringkasan

- Lewatkan tensor dummy berbentuk data aslimu untuk menguji model dan melihat bentuk di tiap tahap.
- Tiga error terbesar: shape, device, dan dtype mismatch.
- `in_features` classifier = hasil flatten keluaran blok terakhir: `hidden_units * 7 * 7 = 490` pada TinyVGG untuk gambar 28 × 28.
- Keluaran akhir `[1, 10]`: satu nilai per kelas.
