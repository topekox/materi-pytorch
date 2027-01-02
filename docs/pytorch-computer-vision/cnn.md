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
| **Input layer** | Menerima input. Perlu ditentukan jumlah channel (`in_channels`) dan bentuk inputnya, karena bentuk input dan output harus selaras dengan masalah dan model |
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
output layer sama dengan **bias** ditambah jumlah dari **bobot** (*weight*) yang dikalikan input di setiap channel.
Jadi, di sini kita juga bertemu dengan bias (vektor) dan bobot (matriks), seperti pada layer linear. Detail
matematisnya bisa kamu dalami sendiri. Yang perlu diketahui sekarang: kita akan memakai kode dari `torch.nn` dan
menyesuaikan hyperparameter-nya dengan masalah kita. Operasinya akan terlihat jelas saat kita menulis kodenya.

### Apa itu bias?

**Bias** adalah angka yang ditambahkan setelah perkalian. Fungsinya menggeser hasil naik atau turun.

```text
hasil = (input × bobot) + bias
```

Contohnya ongkos taksi: 5 ribu per km, ditambah biaya buka pintu 10 ribu.

| Jarak | Tanpa bias (jarak × 5) | Dengan bias (jarak × 5 + 10) |
| --- | --- | --- |
| 0 km | 0 | 10 |
| 2 km | 10 | 20 |
| 4 km | 20 | 30 |

- **5** adalah **bobot**: seberapa besar pengaruh jarak.
- **10** adalah **bias**: nilai dasar yang selalu ada, berapa pun jaraknya.

Tanpa bias, input 0 selalu menghasilkan 0, sehingga tarif taksi seperti ini tidak bisa ditiru dengan benar. Singkatnya, bobot
mengatur **kemiringan** garis, dan bias mengatur **posisinya**.

Nilai bias tidak kita tentukan sendiri. Sama seperti bobot, ia diperbaiki sedikit demi sedikit selama training. Pada
`nn.Conv2d`, setiap filter punya satu bias. Contoh hitungan di bagian berikutnya memakai bias 0 agar lebih sederhana.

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

### Mengapa harus ada ReLU?

**Jawaban singkat:** agar model bisa membuat garis yang berbelok. Tanpa ReLU, model hanya bisa membuat garis lurus.

#### Lihat dulu gambarnya

Misalkan model harus menilai kenyamanan ruangan dari suhunya. Pada 20° kita kedinginan (nilai 5), pada 25° terasa pas
(nilai 10), dan pada 30° kepanasan (nilai 5).

![Garis lurus tidak mengenai tiga titik, garis berbelok mengenai ketiganya](../assets/images/relu-garis.svg)

- **Kiri**: nilainya naik lalu turun, tetapi garis lurus tidak bisa berbalik arah. Digeser atau dimiringkan bagaimana pun,
  ia tidak akan mengenai ketiga titik.
- **Kanan**: ReLU membuat garis bisa **berbelok** di 25°, sehingga ketiga titik kena.

Gambar steak atau pizza jauh lebih rumit daripada tiga titik ini, sehingga model butuh banyak sekali belokan.

#### Apa yang dilakukan ReLU?

Aturannya hanya satu: **angka negatif menjadi 0, angka lain dibiarkan**.

| Masuk | Keluar |
| --- | --- |
| 3 | 3 |
| 0 | 0 |
| -2 | 0 |

Bayangkan sebuah saklar lampu. Angka positif berarti lampu menyala, sedangkan angka negatif membuat lampu mati. Titik saat
lampu berubah dari mati menjadi menyala itulah tempat garisnya berbelok.

**Apakah ReLU hanya peredam?** Bukan. ReLU lebih mirip **pintu satu arah**: angka positif lewat tanpa berubah, angka negatif
ditahan seluruhnya. Peredam mengecilkan semua angka dengan cara yang sama.

| Masuk | Peredam (×0,5) | ReLU |
| --- | --- | --- |
| 6 | 3 | **6** (lewat utuh) |
| 2 | 1 | **2** (lewat utuh) |
| -2 | -1 | **0** (ditahan) |
| -6 | -3 | **0** (ditahan) |

Perbedaan ini penting. Peredam hanyalah perkalian biasa, sehingga grafiknya tetap garis lurus. ReLU memperlakukan angka
positif dan negatif **secara berbeda**, dan itulah yang membuat garisnya berbelok.

ReLU sendiri tidak belajar apa-apa. Bobot dan bias yang menentukan di mana dan ke arah mana garisnya berbelok, sedangkan ReLU
membuat belokan itu mungkin terjadi.

??? example "Lihat hitungan contoh suhu ruangan"
    Aturan penilaiannya sederhana: **mulai dari 10, lalu kurangi 1 untuk setiap derajat yang meleset dari 25°**.

    Suhu bisa meleset ke dua arah, jadi kita hitung dua potongan:

    - **Potongan panas** = ReLU(suhu - 25)
    - **Potongan dingin** = ReLU(25 - suhu)

    Ingat aturan ReLU: angka negatif menjadi 0.

    **Suhu 30° (kepanasan)**

    ```text
    Potongan panas : 30 - 25 =  5  -> positif, tetap 5
    Potongan dingin: 25 - 30 = -5  -> negatif, jadi 0
    Nilai          : 10 - 5 - 0 = 5
    ```

    **Suhu 20° (kedinginan)**

    ```text
    Potongan panas : 20 - 25 = -5  -> negatif, jadi 0
    Potongan dingin: 25 - 20 =  5  -> positif, tetap 5
    Nilai          : 10 - 0 - 5 = 5
    ```

    **Suhu 25° (pas)**

    ```text
    Potongan panas : 25 - 25 = 0
    Potongan dingin: 25 - 25 = 0
    Nilai          : 10 - 0 - 0 = 10
    ```

    Jika ketiga hitungan itu dirangkum dalam tabel:

    | Suhu | Keadaan | Potongan panas | Potongan dingin | Nilai |
    | --- | --- | --- | --- | --- |
    | 20° | kedinginan | 0 (mati) | 5 | 10 - 0 - 5 = **5** |
    | 25° | pas | 0 (mati) | 0 (mati) | 10 - 0 - 0 = **10** |
    | 30° | kepanasan | 5 | 0 (mati) | 10 - 5 - 0 = **5** |

    **Bagaimana jika tanpa ReLU?** Angka negatif tidak diubah menjadi 0. Untuk suhu 30°:

    ```text
    Potongan panas :  5
    Potongan dingin: -5
    Nilai          : 10 - 5 - (-5) = 10   -> salah, seharusnya 5
    ```

    Potongan -5 malah **menambah** nilai dan menghapus potongan panas. Akibatnya semua suhu mendapat nilai 10. ReLU mencegahnya
    dengan mematikan potongan yang tidak berlaku.

    Filter pada CNN bekerja dengan cara serupa. Jika polanya ditemukan, angkanya positif dan diteruskan. Jika tidak, angkanya
    nol atau negatif, dan ReLU mematikannya.

#### Bukankah cukup menambah layer?

Tidak. Tanpa ReLU, **berapa pun jumlah layernya**, hasilnya sama saja dengan satu layer:

```text
2 layer: ×2, ×3          -> sama dengan satu layer ×6
3 layer: ×2, ×3, ×5      -> sama dengan satu layer ×30
4 layer: ×2, ×3, ×5, ×4  -> sama dengan satu layer ×120
```

Begitu seterusnya untuk 10, 100, atau lebih banyak layer. Gambar berikut memakai tiga layer pertama, dan tabel
sesudahnya memakai dua layer. Keduanya **hanya contoh** agar mudah dihitung.

Bayangkan tiap layer seperti mesin pengali: ada angka masuk, dikalikan, lalu hasilnya keluar. Gambar berikut memasukkan angka
1 dan -1 ke layer yang sama, tanpa dan dengan ReLU.

![Banyak layer tanpa ReLU dan dengan ReLU](../assets/images/relu-banyak-layer.svg)

!!! note "Jumlah layernya sama"
    Baris bawah terlihat lebih panjang isinya, tetapi jumlah layernya **sama** dengan baris atas. ReLU di antara layer
    biasanya tidak dihitung sebagai layer karena tidak punya angka yang dipelajari.

    | | Layer 1, 2, 3, dan seterusnya | ReLU |
    | --- | --- | --- |
    | Punya bobot yang dipelajari? | Ya (pengali 2, 3, dan 5) | Tidak |
    | Tugasnya | mengolah angka | mengubah angka negatif menjadi 0 |

    Di PyTorch, ReLU memang ditulis seperti layer, yaitu `nn.ReLU()`.

Sekarang kita hitung lebih rinci dengan contoh dua layer saja. Kotak ReLU pada gambar ini juga bukan layer, jadi kedua baris
tetap berisi dua layer.

![Contoh dua layer tanpa ReLU dan dengan ReLU](../assets/images/relu-dua-layer.svg)

**Tanpa ReLU**

| Masuk | Setelah layer 1 (×2) | Setelah layer 2 (×3) | Langsung ×6 |
| --- | --- | --- | --- |
| 1 | 2 | 6 | 6 |
| 4 | 8 | 24 | 24 |
| -1 | -2 | -6 | -6 |

Dua kolom terakhir **selalu sama**, untuk angka apa pun. Jadi, kedua layer bisa diganti dengan satu layer ×6. Layer kedua
tidak menambah kemampuan apa-apa.

**Dengan ReLU di antara kedua layer**

| Masuk | Layer 1 (×2) | ReLU | Layer 2 (×3) |
| --- | --- | --- | --- |
| 1 | 2 | 2 | 6 |
| 4 | 8 | 8 | 24 |
| -1 | -2 | **0** | **0** |

Sekarang coba cari **satu** layer sebagai penggantinya. Agar 1 menjadi 6, layernya harus ×6. Tetapi dengan ×6,
angka -1 menjadi -6, padahal hasilnya harus 0. Tidak ada satu angka pengali yang cocok untuk keduanya, sehingga kedua layer
**tidak bisa digabung**.

??? note "Bagaimana dengan bias?"
    Layer di PyTorch juga menambahkan bias, misalnya "kalikan 2, tambah 1". Tanpa ReLU, hasilnya tetap bisa digabung:

    ```text
    Layer 1: 2x + 1
    Layer 2: 3 × (2x + 1) + 4 = 6x + 7
    ```

    Dua layer itu sama dengan satu layer "kalikan 6, tambah 7".

    Bersama ReLU, bias menentukan **di mana garisnya berbelok**. Pada contoh suhu ruangan, `ReLU(suhu - 25)` memakai bias
    -25, sehingga garisnya berbelok tepat di 25°.

Hal yang sama berlaku untuk jumlah layer berapa pun. Yang berbeda adalah **kemampuannya**, bukan jumlah layernya:

| | Layer yang dipasang | Kemampuannya setara |
| --- | --- | --- |
| Tanpa ReLU | 2 | 1 layer |
| Tanpa ReLU | 100 | tetap 1 layer |
| Dengan ReLU | 2 | 2 layer, tidak bisa diringkas |
| Dengan ReLU | 100 | jauh lebih banyak dari 1 layer |

??? question "Jadi, dengan atau tanpa ReLU hasilnya sama saja?"
    Tidak. Yang sama hanya **jumlah layernya**, karena ReLU cuma disisipkan di antara layer. **Hasilnya berbeda.** Dengan tiga
    layer pada gambar pertama (×2, ×3, ×5):

    | Masuk | Tanpa ReLU | Dengan ReLU |
    | --- | --- | --- |
    | 1 | 30 | 30 |
    | -1 | **-30** | **0** |

    Untuk angka 1 hasilnya memang sama. Bedanya baru terlihat pada -1, karena ReLU menahan angka negatif.

    Bayangkan dua tim yang sama-sama beranggota 100 orang:

    - **Tanpa ReLU**: pekerjaan seluruh tim sebenarnya bisa dikerjakan satu orang. Anggotanya 100, hasilnya seperti 1 orang.
    - **Dengan ReLU**: setiap orang bisa menambahkan sesuatu yang baru, sehingga 100 orang benar-benar berguna.

Ditumpuk seratus layer pun, hasilnya tetap satu garis lurus. ReLU di antara layer mencegah penggabungan ini, sehingga setiap
layer tambahan benar-benar berguna.

#### ReLU pada feature map

Sekarang kembali ke gambar. Filter tepi yang tadi mencari perubahan **gelap ke terang**. Pada gambar berikut, sisi kirinya
berubah dari gelap ke terang, dan sisi kanannya dari terang ke gelap.

![Feature map sebelum dan sesudah ReLU](../assets/images/relu-feature-map.svg)

- **2** (hijau): pola yang dicari ditemukan, jadi tetap menyala.
- **-2** (merah): polanya kebalikan dari yang dicari, jadi dimatikan menjadi 0.

Tepi terang ke gelap tidak harus hilang dari model, karena filter lain bisa belajar mendeteksinya.

ReLU bukan satu-satunya pilihan. Kelebihan, kelemahan, dan aktivasi lain dibahas di
[Fungsi Aktivasi](../pytorch-classification/fungsi-aktivasi.md).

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

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan.

```python
import torch
from torch import nn

torch.manual_seed(42)

# Satu gambar acak: [batch, color channel, tinggi, lebar]
image = torch.rand(size=(1, 3, 32, 32))

conv_layer = nn.Conv2d(in_channels=3, out_channels=10, kernel_size=3)  # 10 filter
relu_layer = nn.ReLU()
max_pool_layer = nn.MaxPool2d(kernel_size=2)

x = conv_layer(image)
print(f"Setelah Conv2d   : {x.shape}")
x = relu_layer(x)
print(f"Setelah ReLU     : {x.shape}")
x = max_pool_layer(x)
print(f"Setelah MaxPool2d: {x.shape}")
```

```text title="Output"
Setelah Conv2d   : torch.Size([1, 10, 30, 30])
Setelah ReLU     : torch.Size([1, 10, 30, 30])
Setelah MaxPool2d: torch.Size([1, 10, 15, 15])
```

## Ringkasan

- CNN = *convolutional neural network*, model yang baik untuk menemukan pola pada gambar.
- Susunan umumnya: input layer, convolutional layer, aktivasi non-linear, pooling layer, lalu output layer linear.
- Convolutional layer menjalankan operasi jendela bergeser dengan bobot dan bias.
- Bias adalah angka yang ditambahkan setelah perkalian untuk menggeser hasil.
- Feature map dibuat dengan menggeser filter di atas gambar; angka filter dipelajari selama training.
- Aktivasi non-linear seperti ReLU diperlukan agar tumpukan layer tidak setara dengan satu layer saja.
- Ada banyak cara menyusun CNN; contoh ini hanya salah satunya.
