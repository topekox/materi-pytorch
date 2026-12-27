# Model CNN

## Learning objectives

- Mengenal ciri CNN dan susunannya (blok konvolusi dan classifier).
- Mengenal situs CNN Explainer dan arsitektur TinyVGG.
- Memahami bahwa lebih banyak layer berarti lebih banyak kesempatan menemukan pola.

Eksperimen pemodelan ketiga kita adalah **Model 2: convolutional neural network (CNN)**. CNN juga dikenal sebagai *ConvNet*, dan
terkenal karena kemampuannya menemukan pola pada data visual.

## Arsitektur CNN

Polanya sama seperti yang sudah dibahas di sub-bab "Apa itu CNN":

- **Input layer**: seperti model deep learning mana pun, kita memasukkan data.
- **Hidden layer**: pada CNN berupa **convolutional layer**, sering disertai **aktivasi non-linear** dan kadang **pooling layer**.
- **Output layer**: biasanya layer linear.

Nilai-nilai tiap layer bergantung pada masalah yang dikerjakan. Kode yang akan kita tulis sangat mirip dengan model PyTorch
sebelumnya, bedanya pada **jenis layer** yang dipakai.

Alurnya, misalnya: sebuah gambar diubah menjadi tensor (merah, hijau, biru), dilewatkan ke kombinasi layer konvolusi, ReLU, dan
pooling, lalu keluar lewat output layer linear yang menghasilkan satu nilai per kelas. Jangan terlalu terpaku pada urutan layer,
karena kombinasinya sangat beragam, dan riset tentang cara terbaik menyusunnya terus bermunculan. Yang lebih penting adalah
prinsipnya: bagaimana mengubah input menjadi output ideal.

Untuk membuat CNN lebih **dalam** (inilah asal kata *deep* pada deep learning), tambahkan lebih banyak layer. Makin banyak layer,
makin banyak kesempatan model menemukan pola. Setiap layer menjalankan kombinasi operasi matematika yang berbeda pada data, dan
tiap layer menerima input dari layer sebelumnya. (Ada jaringan lanjutan yang memakai input dari layer yang lebih jauh, disebut
*residual connection*, tetapi itu di luar cakupan sekarang.)

## CNN Explainer

Situs favorit untuk mempelajari CNN adalah **CNN Explainer**. Bagian dari bacaan tambahan: luangkan sekitar 20 menit untuk
mengklik dan menjelajahi seluruh situs itu sendiri. Di sana ada gambar masukan (misalnya pizza), lalu rangkaian layer: konvolusi,
ReLU, konvolusi, ReLU, max pool, dan seterusnya. Arsitektur ini berjalan langsung di browser.

Beberapa hal yang bisa kamu lihat:

- Gambar dipecah menjadi tiga kanal warna (merah, hijau, biru), lalu melewati tiap layer.
- Output punya **sepuluh kelas**. Jika kelasnya 100, angka itu diubah menjadi 100, sedangkan bagian lainnya relatif sama. Kelas
  dengan nilai output tertinggi adalah prediksi (untuk gambar pizza, kelas pizza; untuk espresso, kelas espresso).
- Klik pada layer konvolusi: ada input gambar berukuran 64 × 64 × 3 (di situs itu **color channels last**), serta sebuah
  **kernel** (juga disebut **filter**) yang bergeser di atas nilai piksel gambar, mencari pola kecil yang rumit. Angka di tengah
  yang berubah-ubah adalah operasi matematika saat kernel bergeser.
- Ada sepuluh hidden unit, masing-masing mempelajari fitur yang berbeda. Keindahan sekaligus "kutukan" deep learning: kita
  **tidak** mengendalikan apa yang dipelajari masing-masing unit. Keajaibannya, model menemukan sendiri apa yang terbaik.

Kita akan mereplikasi arsitektur ini dengan kode PyTorch. Jika ingin intuisi dan matematika di baliknya, situs itu dan
sumber-sumber lain adalah bacaan tambahan yang baik.

## Mereplikasi arsitektur yang sudah ada

Praktik yang sangat umum di machine learning: menemukan arsitektur yang diketahui bekerja pada suatu masalah, lalu mereplikasinya
dengan kode dan mencobanya pada masalah kita sendiri. Itu yang akan dilakukan pada sub-bab berikutnya.

## Kode lengkap

Arsitektur TinyVGG dalam bentuk kode PyTorch, bisa langsung dijalankan. Penjelasan tiap bagiannya ada di sub-bab
[Model V2 (TinyVGG)](model-v2.md).

```python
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
        x = self.conv_block_2(x)
        x = self.classifier(x)
        return x

torch.manual_seed(42)
model_2 = FashionMNISTModelV2(input_shape=1,     # jumlah kanal warna gambar kita (grayscale = 1)
                              hidden_units=10,   # sama seperti TinyVGG
                              output_shape=len(class_names)).to(device)

model_2
```

## Ringkasan

- CNN (ConvNet) unggul dalam menemukan pola pada data visual.
- Susunan: input layer, hidden layer (konvolusi, aktivasi, pooling), dan output layer linear.
- Lebih banyak layer berarti model lebih dalam dan punya lebih banyak kesempatan menemukan pola.
- CNN Explainer adalah situs yang baik untuk memahami CNN secara visual (sebagai bacaan tambahan).
