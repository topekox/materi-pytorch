# Memahami nn.Conv2d

## Learning objectives

- Menjelaskan apa itu `nn.Conv2d` dan bedanya dengan `nn.Linear`.
- Memahami cara kerja `nn.Conv2d` dan hyperparameter `kernel_size`, `stride`, `padding`.
- Menjalankan data dummy melalui satu layer konvolusi.
- Memperbaiki error bentuk karena dimensi batch.

## Apa itu nn.Conv2d?

`nn.Conv2d` adalah **layer konvolusi** di PyTorch. Tugasnya mencari pola di gambar, misalnya garis, tepi, atau lengkungan.

Bayangkan kamu memeriksa foto memakai kaca pembesar kecil berukuran 3 × 3 piksel. Kaca itu digeser dari kiri ke kanan, lalu dari atas
ke bawah. Di setiap posisi, kamu mencatat satu angka: seberapa cocok bagian itu dengan pola yang dicari.

- Kaca pembesarnya disebut **kernel** atau filter. Isinya adalah bobot yang **dipelajari model saat training**.
- Kumpulan angka yang dicatat disebut **feature map**, yaitu peta letak pola tersebut.

![Kernel, stride, dan padding](../assets/images/conv-kernel.svg)

Arti namanya:

- **`nn`**: modul *neural network* di PyTorch.
- **`Conv`**: *convolution* (konvolusi).
- **`2d`**: kernel bergeser ke dua arah, yaitu tinggi dan lebar. Karena itu cocok untuk gambar.

Arti isinya, dengan contoh layer pertama [Model V2](model-v2.md):

| Argumen | Artinya |
| --- | --- |
| `in_channels=1` | jumlah channel yang masuk: grayscale = 1, gambar berwarna (RGB) = 3 |
| `out_channels=10` | jumlah pola yang dicari, jadi keluarannya 10 feature map |
| `kernel_size=3` | ukuran kaca pembesarnya 3 × 3 piksel |
| `stride=1` | bergeser 1 piksel setiap kali |
| `padding=1` | menambah 1 piksel di sekeliling gambar supaya ukurannya tidak mengecil |

Dengan pengaturan ini, gambar `[1, 28, 28]` keluar sebagai `[10, 28, 28]`: dari satu gambar menjadi 10 peta pola.

### Bedanya dengan nn.Linear

| | `nn.Linear` | `nn.Conv2d` |
| --- | --- | --- |
| Masukan | gambar yang sudah diratakan | gambar utuh |
| Yang dibaca satu neuron | semua piksel sekaligus | piksel yang bertetangga, misalnya 3 × 3 |
| Susunan piksel | tidak lagi terlihat | tetap terjaga |

Karena membaca piksel yang bertetangga, `nn.Conv2d` lebih mudah mengenali bentuk seperti garis dan sudut. Itu sebabnya CNN biasanya lebih
baik untuk gambar.

Jika konvolusinya sendiri masih membingungkan, buka contoh angka sederhana di
[Masih bingung apa itu konvolusi?](cnn-explainer.md#masih-bingung-apa-itu-konvolusi)

## Cara kerjanya

`nn.Conv2d` dan `nn.MaxPool2d` punya premis yang sama dengan semua layer sebelumnya: mencoba mempelajari fitur terbaik untuk mewakili
data. Kita bedah `nn.Conv2d` dengan kode.

Menurut dokumentasi, operasinya secara matematis: output sama dengan suku **bias** ditambah jumlah dari **bobot** yang dikalikan input.
Bobot (tensor) dan bias memanipulasi input sehingga menghasilkan output. Dokumentasi juga memuat cara menghitung bentuk output
(tinggi dan lebar keluaran), yang membantu bila ingin menghitung bentuk input dan output. Nanti ada trik lain untuk itu.

## Data dummy

Kita tiru layer pertama dari CNN Explainer dengan data dummy. Salah satu cara favorit untuk mengujinya.

```python
torch.manual_seed(42)

# Satu batch gambar acak: [batch, color channel, tinggi, lebar] (color channels first)
images = torch.randn(size=(32, 3, 64, 64))
test_image = images[0]

print(f"Image batch shape: {images.shape}")
print(f"Single image shape: {test_image.shape}")
```

```text title="Output"
Image batch shape: torch.Size([32, 3, 64, 64])
Single image shape: torch.Size([3, 64, 64])
```

Ukuran 64 × 64 × 3 adalah ukuran di CNN Explainer, tetapi kita tulis dengan gaya PyTorch (color channels first). `test_image` hanyalah
kumpulan angka acak, bukan gambar sungguhan, sama seperti isi model kita yang masih angka acak. Tugas model nanti: lewatkan data dan
sesuaikan angka-angka acak itu agar mewakili data.

## Satu layer konvolusi

```python
torch.manual_seed(42)

conv_layer = nn.Conv2d(in_channels=3,      # sama dengan jumlah color channel gambar
                       out_channels=10,    # jumlah hidden unit
                       kernel_size=3,      # kernel 3 x 3
                       stride=1,
                       padding=0)
```

- `in_channels=3` harus sama dengan color channel gambar. (Di CNN Explainer urutannya channel terakhir; di PyTorch channel pertama.)
- `out_channels=10`: sepuluh hidden unit, sepuluh filter.
- `kernel_size=3`: **kernel**, juga disebut **filter**, yaitu jendela kecil yang bergeser **piksel demi piksel** di atas gambar dan
  menjalankan operasi matematika pada tiap posisi, lalu menghasilkan satu angka. Angka satu (`3`) sama dengan tuple `(3, 3)`: sembilan petak.
  Apa yang dipelajari kernel sepenuhnya ditentukan model. Itulah keindahan deep learning: ia belajar sendiri cara terbaik mewakili data.
- `stride=1` (bawaan): kernel bergeser **satu piksel** sekali waktu. Jika `stride=2`, kernel melompat dua piksel sekali waktu, sehingga **keluaran
  mengecil** karena ada piksel yang dilewati. Inilah salah satu alasan ukuran layer berkurang seiring data melewati jaringan: CNN berusaha
  **memampatkan** input menjadi representasi yang paling cocok untuk data. Tidak ada gunanya menghafal pola persis; kita ingin pola yang
  bisa digeneralisasi.
- `padding=0`: tidak ada tambahan piksel di tepi gambar. Jika `padding=1`, ditambahkan satu lapis piksel kosong (nol) di sekeliling
  tepi, supaya kernel dapat memproses informasi yang ada di sudut dan tepi gambar.

Nilai-nilai ini di sini disalin persis dari CNN Explainer (kernel 3 × 3, tanpa padding, stride 1). Itu praktik umum bila belum yakin
nilai apa yang dipakai: salin nilai yang sudah ada dan lihat apakah cocok untuk masalahmu, lalu sesuaikan jika tidak.

## Melewatkan data

```python
conv_output = conv_layer(test_image)
```

Ini menghasilkan error bentuk, salah satu masalah paling umum di deep learning. Layer konvolusi mengharapkan tensor **empat dimensi**
(dengan dimensi batch), sedangkan `test_image` tiga dimensi (`[3, 64, 64]`). Tambahkan dimensi batch dengan `unsqueeze`:

```python
conv_output = conv_layer(test_image.unsqueeze(dim=0))
conv_output.shape
```

```text title="Output"
torch.Size([1, 10, 62, 62])
```

(Versi PyTorch yang lebih baru mungkin tidak memunculkan error pada input tiga dimensi, tetapi cara di atas selalu bisa dipakai.)

Perhatikan bentuk input dan outputnya:

- Input: 3 channel. Karena `out_channels=10`, output punya 10 channel.
- Ukuran 64 × 64 menjadi **62 × 62**, karena kernel 3 × 3 dengan stride 1 tanpa padding.
- Angka `1` di depan adalah ukuran batch (satu gambar).

Angka-angka di dalamnya acak, karena gambarnya acak dan layernya diinisialisasi dengan angka acak. Yang perlu diperhatikan hanya
bentuknya. PyTorch menjalankan seluruh operasi matematikanya di balik layar. Kamu bisa saja mengodekan semuanya secara manual, tetapi memakai
layer PyTorch jauh lebih mudah.

## Eksperimen

Ubah nilai-nilai ini dan lihat bentuk keluarannya:

- **`kernel_size` lebih besar**: keluaran makin kecil, karena kernel yang lebih besar bergeser di atas gambar.
- **`stride=2`**: ukuran keluaran kira-kira menjadi setengahnya, karena kernel melompat dua piksel.
- **`padding=1`** (dengan kernel 3 dan stride 1): keluaran kembali berukuran 64 × 64, karena ditambah satu piksel nol di tepi.

Cobalah sendiri dengan berbagai nilai pada gambar dummy. Apa yang terjadi jika `out_channels` diubah menjadi 64? Coba lihat.

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan.

```python
import torch
from torch import nn

torch.manual_seed(42)

# Satu batch gambar acak: [batch, color channel, tinggi, lebar] (color channels first)
images = torch.randn(size=(32, 3, 64, 64))
test_image = images[0]

print(f"Image batch shape: {images.shape}")
print(f"Single image shape: {test_image.shape}")

torch.manual_seed(42)

conv_layer = nn.Conv2d(in_channels=3,      # sama dengan jumlah color channel gambar
                       out_channels=10,    # jumlah hidden unit
                       kernel_size=3,      # kernel 3 x 3
                       stride=1,
                       padding=0)

conv_output = conv_layer(test_image.unsqueeze(dim=0))
conv_output.shape
```

## Ringkasan

- `nn.Conv2d` adalah layer konvolusi: mencari pola di gambar dengan kernel yang isinya dipelajari saat training.
- `nn.Conv2d` menggeser kernel (filter) di atas gambar dengan `stride` tertentu, dan `padding` menambahkan piksel di tepi.
- `in_channels` harus sama dengan color channel input; `out_channels` adalah jumlah hidden unit.
- Input konvolusi berbentuk empat dimensi `[batch, channel, tinggi, lebar]`; gunakan `unsqueeze(0)` untuk gambar tunggal.
- Stride yang lebih besar dan kernel yang lebih besar memperkecil keluaran; padding mempertahankannya.
