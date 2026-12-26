# Apa itu CNN

## Learning objectives

- Memahami apa itu convolutional neural network (CNN).
- Mengenali layer-layer penyusun CNN yang umum.
- Memahami bahwa susunan CNN bisa sangat bervariasi.
- Memahami bagaimana feature dibuat dari sebuah gambar.

Pada sub-bab sebelumnya kita melihat bahwa CNN adalah model deep learning yang sangat baik mengenali pola pada gambar.
Pertanyaannya: apa itu CNN?

Singkatan CNN di sini berarti *convolutional neural network*, bukan situs berita. Sumber penjelasan tentang CNN
sangat banyak (panduan lengkap, video, gambar). Mana yang terbaik adalah yang paling kamu pahami. Materi ini
berorientasi **kode dulu**: kita akan paham dengan menulis dan menjalankan kodenya.

![Arsitektur CNN yang umum](../assets/images/cnn-architecture.svg)

## Arsitektur CNN yang umum

Berikut salah satu arsitektur umum CNN. Ini kode PyTorch yang nanti akan kita bangun, dan setiap layer punya parameter yang
nanti kita sesuaikan dengan masalah kita.

| Layer | Fungsi |
| --- | --- |
| **Input layer** | Menerima input. Perlu ditentukan jumlah kanal (`in_channels`) dan bentuk inputnya, karena bentuk input dan output harus selaras dengan masalah dan model |
| **Convolutional layer** | Menjalankan operasi matematika berupa *jendela yang bergeser* (konvolusi) di atas gambar atau tensor untuk menemukan pola |
| **Aktivasi non-linear** | Diperlukan karena data biasanya tidak hanya berupa garis lurus. Kita butuh garis lurus dan tidak lurus untuk menggambar pola |
| **Pooling layer** | Meringkas hasil dari layer sebelumnya |
| **Output layer** (linear) | Mengubah keluaran menjadi bentuk yang kita inginkan, yaitu jumlah kelas |

Polanya sama seperti jaringan lain: ada input layer, beberapa hidden layer yang melakukan operasi matematika pada data,
lalu output layer yang mengubah hasilnya ke bentuk yang diinginkan. Gambar masuk, melewati semua layer (nanti disusun dengan
`nn.Sequential`), lalu method `forward` mengembalikan nilai yang bisa dikonversi menjadi nama kelas. Hasil itu
kemudian dapat dihubungkan ke aplikasi computer vision.

### Contoh pada sebuah gambar

Gambar berikut memperlihatkan perjalanan satu gambar steak melewati layer-layer tersebut. Jendela kecil pada
convolutional layer bergeser di atas gambar dan menghasilkan *feature map*, lalu aktivasi dan pooling mengolahnya.
Di akhir, nilai-nilai itu diratakan (*flatten*) dan layer linear mengubahnya menjadi satu nilai per kelas.

![Gambar steak melewati layer CNN](../assets/images/cnn-contoh-gambar.svg)

Jumlah feature map, pola di dalamnya, dan panjang batang output pada gambar hanya ilustrasi, bukan hasil model.

## Apa yang terjadi di convolutional layer?

Seperti layer lain di jaringan saraf, layer ini melakukan operasi pada data masukan. Menurut dokumentasi `nn.Conv2d`,
output layer sama dengan **bias** ditambah jumlah dari **bobot** (*weight*) yang dikalikan input di setiap kanal.
Jadi, di sini kita juga bertemu dengan bias (vektor) dan bobot (matriks), seperti pada layer linear. Detail
matematisnya bisa kamu dalami sendiri. Yang perlu diketahui sekarang: kita akan memakai kode dari `torch.nn` dan
menyesuaikan hyperparameter-nya dengan masalah kita. Operasinya akan terlihat jelas saat kita menulis kodenya.

## Bagaimana feature dibuat

Di CNN, **feature** adalah pola yang ditemukan pada gambar, misalnya garis, tepi, atau sudut. Hasil pencarian satu pola
di seluruh gambar disebut **feature map**, yaitu peta yang menunjukkan di mana pola itu muncul.

### 1. Gambar adalah angka

Anggap ada gambar hitam-putih kecil berukuran 4 × 4, dengan 0 berarti gelap dan 1 berarti terang. Sisi kirinya gelap dan
sisi kanannya terang:

```text
0  0  1  1
0  0  1  1
0  0  1  1
0  0  1  1
```

### 2. Siapkan filter

**Filter** (*kernel*) adalah kotak angka kecil yang berfungsi sebagai pendeteksi pola. Filter 2 × 2 berikut mencari tepi
dari gelap ke terang:

```text
-1  1
-1  1
```

### 3. Geser filter di atas gambar

Di setiap posisi, angka filter dikalikan dengan angka gambar yang ditutupinya, lalu dijumlahkan. Operasi ini disebut
**konvolusi**.

![Satu langkah konvolusi: bagian gambar dikalikan filter lalu dijumlahkan](../assets/images/cnn-konvolusi.svg)

Gambar di atas memperlihatkan posisi tengah pada baris pertama. Kotak oranye menandai bagian yang sedang ditutupi filter
dan tempat hasilnya disimpan. Filter lalu bergeser ke posisi berikutnya. Perhitungan tiga posisi pada baris itu:

| Posisi | Bagian gambar (baris atas, baris bawah) | Perhitungan | Hasil |
| --- | --- | --- | --- |
| Kiri, daerah gelap | `0 0`, `0 0` | (0×-1) + (0×1) + (0×-1) + (0×1) | 0 |
| Tengah, batas gelap-terang | `0 1`, `0 1` | (0×-1) + (1×1) + (0×-1) + (1×1) | 2 |
| Kanan, daerah terang | `1 1`, `1 1` | (1×-1) + (1×1) + (1×-1) + (1×1) | 0 |

Setelah semua posisi dihitung, hasilnya adalah feature map 3 × 3. Angka 2 menunjukkan letak tepinya:

```text
0  2  0
0  2  0
0  2  0
```

### 4. Aktivasi dan pooling

**ReLU** mengubah semua angka negatif menjadi 0 dan membiarkan angka positif. Pada contoh ini tidak ada yang berubah.

**Pooling** mengecilkan feature map dengan mengambil ringkasannya. *Max pooling* mengambil angka terbesar di tiap daerah.
Dengan jendela 2 × 2 yang bergeser satu langkah, hasilnya:

```text
2  2
2  2
```

Ukurannya mengecil, tetapi informasi bahwa ada tepi tetap tersimpan. Dalam praktik, jendelanya biasanya bergeser dua
langkah sehingga pengecilannya lebih besar.

### Filter dipelajari sendiri oleh model

Pada contoh di atas angka filternya kita pilih sendiri. Pada CNN, angka filter mula-mula **acak**, lalu diperbaiki
sedikit demi sedikit selama training:

1. Model menebak kelas gambar.
2. **Loss function** menghitung seberapa salah tebakannya.
3. **Backpropagation** menghitung arah perbaikan.
4. **Optimizer** mengubah angka filter.

### Feature bertingkat

Satu convolutional layer punya banyak filter, sehingga menghasilkan banyak feature map. Jika layer ditumpuk, umumnya
pola yang dikenali makin rumit:

| Layer | Pola yang biasanya dikenali |
| --- | --- |
| Awal | garis, tepi, warna |
| Tengah | tekstur, lengkungan, bentuk sederhana |
| Akhir | bagian objek, misalnya bekas panggangan pada steak |

Di PyTorch, konvolusi, aktivasi, dan pooling ditulis seperti ini:

```python
nn.Conv2d(in_channels=3, out_channels=10, kernel_size=3)  # 10 filter
nn.ReLU()
nn.MaxPool2d(kernel_size=2)
```

## Catatan penting

Arsitektur di atas disebut "umum" dengan alasan: arsitektur seperti ini terus berubah, dan ini adalah CNN yang
paling dasar. Seiring waktu kamu akan belajar membangun model yang lebih rumit, dan juga **memakai** model yang sudah
ada, seperti yang dibahas di bab *transfer learning* nanti.

Ada hampir tak terbatas cara menumpuk layer CNN. Gambar di atas hanya memperlihatkan satu contoh.

Cara terbaik berlatih adalah dengan menulis kodenya. Sub-bab berikutnya langsung ke notebook.

## Ringkasan

- CNN = *convolutional neural network*, model yang baik untuk menemukan pola pada gambar.
- Susunan umumnya: input layer, convolutional layer, aktivasi non-linear, pooling layer, lalu output layer linear.
- Convolutional layer menjalankan operasi jendela bergeser dengan bobot dan bias.
- Feature map dibuat dengan menggeser filter di atas gambar; angka filter dipelajari selama training.
- Ada banyak cara menyusun CNN; contoh ini hanya salah satunya.
