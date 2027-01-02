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

![Foto pizza dipecah menjadi channel merah, hijau, biru, lewat konvolusi, ReLU, dan pooling, lalu output pizza, steak, atau sushi](../assets/images/cnn-alur-pizza.svg)

Baca dari kiri ke kanan:

1. **Gambar masukan** diubah menjadi **tensor** dengan tiga channel: merah, hijau, dan biru.
2. Tensor melewati **konvolusi** (mencari pola), **ReLU** (aktivasi non-linear), dan **pooling** (memampatkan). Kotak putus-putus
   menandai bagian yang bisa diulang dan disusun dengan banyak cara.
3. **Output layer linear** menghasilkan satu nilai per kelas. Nilai tertinggi menjadi prediksinya, di sini pizza.

Untuk membuat CNN lebih **dalam** (inilah asal kata *deep* pada deep learning), tambahkan lebih banyak layer. Makin banyak layer,
makin banyak kesempatan model menemukan pola. Setiap layer menjalankan kombinasi operasi matematika yang berbeda pada data, dan
tiap layer menerima input dari layer sebelumnya. (Ada jaringan lanjutan yang memakai input dari layer yang lebih jauh, disebut
*residual connection*, tetapi itu di luar cakupan sekarang.)

![Layer awal mengenali garis, layer tengah lengkung dan sudut, layer dalam bagian objek, lalu output pizza](../assets/images/cnn-makin-dalam.svg)

Bayangkan menyusun gambar dari potongan: garis menjadi lengkung dan sudut, lengkung dan sudut menjadi bagian objek, lalu bagian
objek menjadi petunjuk untuk memilih kelas. Pembagian ini hanya gambaran umum. Pola yang benar-benar dipelajari tiap layer
ditentukan oleh model saat training.

## CNN Explainer

Situs favorit untuk mempelajari CNN adalah **CNN Explainer**. Bagian dari bacaan tambahan: luangkan sekitar 20 menit untuk
mengklik dan menjelajahi seluruh situs itu sendiri. Di sana ada gambar masukan (misalnya pizza), lalu rangkaian layer: konvolusi,
ReLU, konvolusi, ReLU, max pool, dan seterusnya. Arsitektur ini berjalan langsung di browser.

![Arsitektur TinyVGG: gambar, dua blok konvolusi, lalu classifier, beserta bentuk tensor tiap layer](../assets/images/cnn-tinyvgg.svg)

Cara membaca gambarnya:

- **Gambar** masuk sebagai 3 channel berukuran 64 × 64.
- **Conv** menghasilkan 10 channel, satu untuk tiap hidden unit. Pada gambar hanya digambar lima lembar agar tidak penuh.
- **ReLU** tidak mengubah ukuran, hanya mengubah nilai negatif menjadi 0.
- **Max pool** membagi dua tinggi dan lebarnya.
- **Flatten** menyambung semua angka menjadi satu vektor: 10 × 13 × 13 = 1.690 nilai, lalu **Linear** mengubahnya menjadi 10 nilai,
  satu per kelas.

!!! note "Ukurannya berbeda dengan kode kita"
    CNN Explainer memakai gambar 64 × 64 tanpa padding. Kode di bawah memakai FashionMNIST 28 × 28 dengan `padding=1`, sehingga
    konvolusi tidak mengubah ukuran dan hanya max pool yang mengecilkannya: 28 → 14 → 7. Itulah asal angka
    `hidden_units * 7 * 7`. Susunan layernya sama.

Beberapa hal yang bisa kamu lihat:

- Gambar dipecah menjadi tiga color channel (merah, hijau, biru), lalu melewati tiap layer.
- Output punya **sepuluh kelas**. Jika kelasnya 100, angka itu diubah menjadi 100, sedangkan bagian lainnya relatif sama. Kelas
  dengan nilai output tertinggi adalah prediksi (untuk gambar pizza, kelas pizza; untuk espresso, kelas espresso).
- Klik pada layer konvolusi: ada input gambar berukuran 64 × 64 × 3 (di situs itu **color channels last**), serta sebuah
  **kernel** (juga disebut **filter**) yang bergeser di atas nilai piksel gambar, mencari pola kecil yang rumit. Angka di tengah
  yang berubah-ubah adalah operasi matematika saat kernel bergeser.
- Ada sepuluh hidden unit, masing-masing mempelajari fitur yang berbeda. Keindahan sekaligus "kutukan" deep learning: kita
  **tidak** mengendalikan apa yang dipelajari masing-masing unit. Keajaibannya, model menemukan sendiri apa yang terbaik.

### Masih bingung apa itu konvolusi?

Buka dua penjelasan berikut. Mulailah dari yang pertama.

??? question "Apa itu konvolusi? Contoh paling sederhana"
    Lupakan dulu warna dan istilahnya. Pakai gambar hitam-putih yang sangat kecil.

    **1. Bagi komputer, gambar adalah angka.** Misalkan 0 = hitam dan 9 = putih. Gambar ini kirinya hitam dan kanannya putih:

    ```text
    0 0 9 9
    0 0 9 9
    0 0 9 9
    ```

    **2. Di mana batas hitam dan putihnya?** Di tiap posisi, hitung **angka kanan dikurangi angka kiri**:

    ```text
    0 ke 0  ->  0 - 0 = 0   tidak ada batas
    0 ke 9  ->  9 - 0 = 9   ADA BATAS
    9 ke 9  ->  9 - 9 = 0   tidak ada batas
    ```

    **3. Lakukan di semua baris:**

    ```text
    0 9 0
    0 9 0
    0 9 0
    ```

    Angka 9 muncul tepat di tempat batasnya. **Itulah konvolusi**: satu hitungan kecil yang sama, digeser ke seluruh gambar,
    untuk menemukan sesuatu.

    | Yang kita lakukan | Namanya |
    | --- | --- |
    | Hitungan "kanan dikurangi kiri" | **kernel** atau filter |
    | Menggesernya ke seluruh gambar | **konvolusi** |
    | Hasilnya, yaitu peta letak batas | **feature map** |

    Jika hitungannya diganti, yang ditemukan juga berbeda. Misalnya, "bawah dikurangi atas" menemukan batas mendatar. Sepuluh
    hitungan berbeda menghasilkan sepuluh peta. Pada CNN, hitungan itu tidak kita tulis sendiri: model mempelajarinya saat training.

    **Coba jawab:** jika satu baris gambar berisi `5 5 5 5` (abu-abu semua), apa hasil "kanan dikurangi kiri", dan apa artinya?

    ??? success "Jawaban"
        Hasilnya `0 0 0`. Artinya tidak ada batas di baris itu, karena warnanya sama semua.

??? question "Apakah konvolusi mengubah gambar menjadi beberapa warna?"
    Tidak. Konvolusi **tidak mengubah warna gambar**. Konvolusi menggeser filter kecil (kernel) di atas gambar untuk **mencari
    pola**, misalnya garis, tepi, atau sudut.

    Dua hal ini mudah tertukar:

    | | Color channel (merah, hijau, biru) | Hasil konvolusi (*feature map*) |
    | --- | --- | --- |
    | Asalnya | sudah ada di gambar sejak awal | dihitung oleh layer konvolusi |
    | Isinya | seberapa merah, hijau, atau biru tiap piksel | seberapa kuat sebuah pola muncul di tiap posisi |
    | Jumlahnya | 3 untuk gambar berwarna, 1 untuk grayscale | sesuai `out_channels`, misalnya 10 |

    Contohnya pada foto pizza:

    1. Foto masuk sebagai 3 channel: merah, hijau, biru. Ini belum konvolusi, memang begitu cara komputer menyimpan gambar.
    2. Filter pertama mungkin peka terhadap **garis tegak**. Filter itu membaca ketiga channel sekaligus, lalu menghasilkan satu
       peta: angka besar di tempat yang ada garis tegaknya, angka kecil di tempat lain.
    3. Filter kedua mungkin peka terhadap **garis miring**, dan menghasilkan peta lain.
    4. Dengan 10 filter, hasilnya 10 peta pola, **bukan** 10 versi warna.

    Jadi, `3 × 64 × 64` menjadi `10 × 62 × 62` berarti dari **3 color channel** menjadi **10 peta pola**.

    Kebingungan ini wajar, karena PyTorch menyebut keduanya *channel*, dan feature map sering ditampilkan berwarna-warni. Warna
    itu hanya pewarnaan dari Matplotlib atau situsnya supaya angkanya mudah dilihat.

    Ibaratnya, konvolusi seperti memeriksa foto dengan 10 kaca pembesar: yang satu khusus mencari garis tegak, yang lain mencari
    lengkungan, dan seterusnya. Bedanya, model menentukan sendiri apa yang dicari tiap kaca pembesar saat training.

### Satu hidden unit, tiga channel

Kernel yang bergeser di atas gambar berwarna sebenarnya terdiri dari tiga lembar, satu untuk tiap channel:

![Tiga color channel dikalikan tiga kernel, dijumlahkan bersama bias, menjadi satu angka di feature map](../assets/images/cnn-tiga-kanal.svg)

1. Tiap channel dikalikan dengan kernelnya sendiri, lalu dijumlahkan: merah 6, hijau 6, biru −2.
2. Ketiganya dijumlahkan dan ditambah bias: 6 + 6 − 2 + 1 = **11**.
3. Angka 11 mengisi **satu** posisi pada *feature map*. Kernel lalu bergeser untuk mengisi posisi berikutnya.

Hasil satu hidden unit adalah satu feature map. Dengan sepuluh hidden unit, keluarannya sepuluh feature map, sehingga bentuknya
berubah dari 3 channel menjadi 10 channel.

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
model_2 = FashionMNISTModelV2(input_shape=1,     # jumlah color channel gambar kita (grayscale = 1)
                              hidden_units=10,   # sama seperti TinyVGG
                              output_shape=len(class_names)).to(device)

model_2
```

## Ringkasan

- CNN (ConvNet) unggul dalam menemukan pola pada data visual.
- Susunan: input layer, hidden layer (konvolusi, aktivasi, pooling), dan output layer linear.
- Lebih banyak layer berarti model lebih dalam dan punya lebih banyak kesempatan menemukan pola.
- CNN Explainer adalah situs yang baik untuk memahami CNN secara visual (sebagai bacaan tambahan).
