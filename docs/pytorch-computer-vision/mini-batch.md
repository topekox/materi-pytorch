# Mini-Batch

## Learning objectives

- Memahami mengapa data dipecah menjadi mini-batch.
- Mengetahui peran `DataLoader` dan mengapa data latih diacak.
- Menghubungkan batch size dengan jumlah batch per epoch.

![Dataset dibagi menjadi mini-batch](../assets/images/mini-batch.svg)

## Pertanyaan sebelum menyiapkan data

Kita punya 60.000 gambar pakaian untuk diklasifikasikan menjadi sepuluh kelas. Setelah melihat banyak sampel, pertanyaan untuk
dipikirkan: bisakah gambar-gambar ini dimodelkan dengan **garis lurus saja**, atau butuh **non-linearitas**? Tidak perlu
dijawab sekarang. Kamu boleh mencoba sendiri membuat modelnya, lalu mengujinya.

## Dari dataset ke DataLoader

Saat ini data kita berupa `Dataset` PyTorch (`train_data` dan `test_data`, dengan transform `ToTensor` yang sama). Kita ingin
mengubahnya menjadi **`DataLoader`**, yaitu *iterable* Python di atas dataset. Lebih tepatnya, kita memecah data menjadi
**batch** atau **mini-batch**.

Mengapa tidak melihat 60.000 gambar sekaligus? Dataset ini sebenarnya kecil: gambarnya hanya 28 × 28 piksel, dan 60.000 gambar
tergolong kecil untuk skala deep learning (dataset modern bisa berjuta-juta gambar). Perangkat keras mungkin masih bisa
menampungnya, tetapi akan butuh banyak memori, dan untuk dataset besar tidak muat di RAM atau memori GPU. Maka kita pecah
menjadi kelompok-kelompok kecil, misalnya 32 gambar sekali waktu (*batch size* 32).

Dua alasan utama:

1. **Lebih efisien secara komputasi.** Perangkat keras mungkin tidak sanggup menyimpan 60.000 gambar dalam memori sekaligus.
2. **Memberi jaringan lebih banyak kesempatan memperbarui gradien per epoch.** Jika melihat 60.000 gambar sekaligus, kita hanya
   mendapat **satu** pembaruan per epoch. Jika melihat 32 gambar sekali waktu, bobot diperbarui oleh optimizer setiap 32
   gambar. Ini akan lebih jelas ketika kita menulis training loop.

32 adalah batch size yang umum pada masalah tingkat pemula. Nilainya bisa diubah, dan kamu akan menemukan angka lain. Konsep
mini-batch sangat umum di deep learning dan berlaku juga untuk teks maupun audio. Untuk teorinya, cari "mini-batch gradient
descent".

## Diacak (shuffle)

`DataLoader` untuk data latih diberi `shuffle=True`. Mengapa? Jika dataset kebetulan berurutan, misalnya semua celana
berderet, lalu semua kaus, lalu semua sandal, kita tidak ingin jaringan menghafal **urutan** data. Kita ingin ia mengingat
pola antar kelas. Maka data dicampur. Hasilnya: batch 0 berisi 32 sampel acak, batch 1 berisi 32 sampel acak lainnya, dan
seterusnya.

Jumlah batch = jumlah sampel dibagi batch size. Untuk data latih: 60.000 ÷ 32 = 1875 batch. Untuk data uji (10.000 sampel),
datanya juga dibatch, tetapi **tidak diacak**: model tidak pernah melihat data uji saat training, dan urutan tetap
mempermudah membandingkan beberapa model.

Dengan gambar FashionMNIST yang sudah kita lihat di sub-bab [Visualisasi Gambar](visualisasi-gambar.md), pembagiannya seperti ini:

![FashionMNIST diacak lalu dibagi menjadi 1875 batch berisi 32 gambar](../assets/images/fashion-mnist-batch.svg)

- Setiap batch berisi campuran kelas karena data latih diacak. Susunan gambar di tiap batch pada ilustrasi ini hanya contoh.
- Tiap gambar membawa labelnya, misalnya `9` untuk Ankle boot dan `6` untuk Shirt.
- Dalam satu epoch, setiap gambar muncul tepat di satu batch.

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan. Penjelasan `DataLoader` baris demi baris
ada di sub-bab [DataLoader](dataloader.md).

```python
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
```

## Ringkasan

- `DataLoader` membagi dataset menjadi mini-batch (contoh: 32 gambar).
- Alasannya: efisiensi memori dan lebih banyak pembaruan gradien per epoch.
- Data latih diacak agar model tidak menghafal urutan. Data uji tidak diacak.
- Batch size adalah hyperparameter yang bisa diubah.
