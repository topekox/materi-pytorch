# Model V2 (TinyVGG)

## Learning objectives

- Membangun CNN pertama dengan `nn.Conv2d` dan `nn.MaxPool2d`.
- Memahami konsep blok konvolusi dan classifier.
- Mengenali hyperparameter layer konvolusi: `kernel_size`, `stride`, `padding`.

Kita menulis `FashionMNISTModelV2`, sebuah model yang mereplikasi arsitektur **TinyVGG** dari situs CNN Explainer. Di dunia riset,
penulis makalah yang memperkenalkan sebuah model biasanya menamainya agar mudah dirujuk, misalnya TinyVGG. (Ada juga VGG, ResNet, LeNet,
AlexNet, dan lain-lain. Cari "popular CNN architectures" untuk melihat banyak pilihan.)

Model ini memakai dua layer yang belum pernah kita lihat: `nn.Conv2d` dan `nn.MaxPool2d`. Seperti layer lain, tujuannya mempelajari
fitur terbaik untuk mewakili data. Kali ini kita tulis seluruh modelnya dulu, lalu di sub-bab berikutnya kita bedah layer-layer tersebut.

## Blok konvolusi

Kombinasi beberapa layer biasanya disebut **blok konvolusi** (*convolutional block*). CNN yang lebih dalam bisa terdiri dari beberapa blok,
dan satu blok terdiri dari beberapa layer. Arsitektur secara keseluruhan terdiri dari banyak blok, seperti Lego.

Pada TinyVGG, satu blok berisi: Conv2d, ReLU, Conv2d, ReLU, MaxPool2d. Ada dua blok yang identik, lalu satu output layer.

![Arsitektur FashionMNISTModelV2: gambar 1 × 28 × 28, dua blok konvolusi, lalu classifier dengan 10 keluaran](../assets/images/model-v2-tinyvgg.svg)

Cara membacanya, dari kiri ke kanan:

- **Nama di atas kotak** sama dengan nama di kode: `conv_block_1`, `conv_block_2`, dan `classifier`.
- **Angka di bawah layer** adalah channel × tinggi × lebar (dimensi batch tidak digambar). Channel naik dari 1 menjadi 10 di `Conv2d` pertama,
  lalu tetap 10 karena `hidden_units=10`.
- **Parameter `Conv2d`** = (channel masuk × 3 × 3 + 1 bias) × channel keluar. Layer pertama: (1 × 9 + 1) × 10 = 100. Layer berikutnya:
  (10 × 9 + 1) × 10 = 910.
- **Parameter `Linear`** = (490 + 1 bias) × 10 = 4.910.
- **Titik oranye** menandai contoh kelas dengan nilai tertinggi, yaitu kelas yang diprediksi model.

Model yang sama bisa juga digambar sebagai jaringan neuron, seperti pada [Model V1](model-v1.md):

![Jaringan neuron Model V2: sepuluh neuron di tiap Conv2d, ReLU dan MaxPool2d per channel, Flatten 490 angka, lalu 10 kelas](../assets/images/model-v2-neuron.svg)

- **Satu lingkaran di blok konvolusi** menghasilkan satu *feature map*, yaitu satu gambar kecil, bukan satu angka. Inilah bedanya dengan
  neuron di Model V1. Sepuluh lingkaran = `hidden_units=10`.
- **Garis menuju `Conv2d`** masing-masing adalah satu kernel 3 × 3 yang dilatih. Ikuti garis merah muda: satu neuron membaca kesepuluh channel
  sebelumnya, jadi punya 10 kernel dan 1 bias.
- **Garis lurus** menuju `ReLU`, `MaxPool2d`, dan `Flatten` tidak punya bobot. Tiap channel diolah sendiri-sendiri.
- **Kotak 49** adalah satu channel 7 × 7 yang diratakan. Sepuluh kotak memberi 490 angka, dan setiap neuron `Linear` membaca semuanya untuk
  menghasilkan satu nilai bagi kelasnya.

!!! note "Mengapa 7 × 7, bukan 13 × 13?"
    CNN Explainer memakai gambar 64 × 64 tanpa padding, sehingga blok keduanya berakhir di 13 × 13. Gambar FashionMNIST berukuran 28 × 28
    dan model kita memakai `padding=1`, sehingga hasilnya 7 × 7. Angka 490 di gambar adalah nilai `in_features` yang benar. Di kode
    halaman ini nilainya masih sementara, dan kita mencarinya di sub-bab [Forward Pass dengan Data Dummy](forward-dummy.md).

## Kodenya

```python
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
            nn.Linear(in_features=hidden_units * 0,  # nilai sementara, lihat sub-bab berikutnya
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
```

Berikut kode yang sama, dengan setiap baris layer dipasangkan dengan neuronnya. Baca dari atas ke bawah, sesuai urutan data di `forward`:

![Setiap baris kode Model V2 dipasangkan dengan baris neuron dan bentuk keluarannya, dari gambar sampai 10 kelas](../assets/images/model-v2-kode-neuron.svg)

- **`hidden_units`** menentukan jumlah lingkaran per baris. Jika diganti menjadi 20, tiap baris di kedua blok punya 20 lingkaran.
- **`input_shape`** menentukan jumlah masukan untuk `Conv2d` pertama. Gambar kita grayscale, jadi hanya satu.
- **`output_shape`** menentukan jumlah neuron di baris terakhir: satu untuk setiap kelas.
- **Keluaran satu baris menjadi masukan baris berikutnya.** Karena itu `in_channels` harus sama dengan `out_channels` dari `Conv2d` sebelumnya.

Penulisan `Conv2d` di gambar disingkat (`3` berarti `kernel_size=3`). Pada `nn.Linear`, gambar memakai nilai yang benar,
`hidden_units * 7 * 7`, sedangkan kode di atas masih memakai nilai sementara.

## Penjelasan

- **Parameter konstruktor** sama seperti biasanya: `input_shape`, `hidden_units`, `output_shape`.
- **`nn.Conv2d`**: layer konvolusi, yaitu layer yang mencari pola di gambar (garis, tepi, lengkungan) dengan menggeser kernel kecil.
  `2d` karena data kita punya tinggi dan lebar (ada juga 1D untuk data satu dimensi dan 3D untuk tiga dimensi). Penjelasan dari dasar
  ada di [Memahami nn.Conv2d](conv2d.md).
    - `in_channels`: jumlah color channel data visual. Untuk layer pertama itu `input_shape`; untuk layer berikutnya itu `hidden_units`,
      karena keluaran layer sebelumnya menjadi masukan layer ini.
    - `out_channels`: jumlah hidden unit (`hidden_units`).
    - `kernel_size`, `stride`, dan `padding`: nilai-nilai yang bisa kita atur sendiri, jadi disebut **hyperparameter**. Bisa berupa
      satu angka atau tuple (`3` sama dengan `(3, 3)`).
- **`nn.MaxPool2d(kernel_size=2)`**: layer pooling yang mengambil nilai **maksimum** dari jendela (di sini 2 × 2). Kita bahas lebih lanjut
  nanti. Layer ini tidak punya parameter yang bisa dipelajari.
- Dua blok identik: blok kedua dibuat dengan kombinasi layer yang sama, dengan `in_channels` dan `out_channels` sama dengan `hidden_units`,
  supaya aliran data lurus melewati semua layer (keluaran suatu layer cocok dengan masukan layer berikutnya).
- **Classifier**: setelah dua blok kita punya tensor multidimensi (`[batch, 10, 7, 7]`), jadi kita ratakan dengan `nn.Flatten()`
  menjadi satu vektor fitur, lalu diteruskan ke `nn.Linear` dengan `out_features=output_shape` (satu nilai per kelas). Layer terakhir pada
  model klasifikasi biasa disebut *classifier layer*.
- Dua blok sebelumnya bertindak sebagai **feature extractor**: mempelajari pola yang paling baik mewakili data. Classifier lalu
  mengklasifikasikan fitur itu ke kelas target.
- `in_features` pada `nn.Linear` classifier kita isi sementara dengan `hidden_units * 0` supaya tidak error. Menghitung nilai sebenarnya
  kadang rumit, dan ada trik untuk menentukannya yang dibahas nanti.
- Pada `forward`, data melewati `conv_block_1`, lalu `conv_block_2`, lalu `classifier`. Kita mencetak bentuk di setiap tahap untuk
  memantau perubahannya.

### Kernel, padding, dan stride

Ketiga pengaturan `nn.Conv2d` itu bekerja bersama seperti ini:

![Padding menambah bingkai nol, kernel 3 × 3 bergeser 1 piksel, dan keluarannya tetap 5 × 5, beserta rumus ukuran keluaran](../assets/images/model-v2-kernel-padding-stride.svg)

1. **`padding=1`** menambah bingkai angka 0 di sekeliling gambar, sehingga kernel juga bisa membaca bagian tepi.
2. **`kernel_size=3`** menentukan ukuran jendelanya, yaitu 3 × 3.
3. **`stride=1`** menggeser jendela itu 1 piksel setiap kali.
4. Setiap posisi menghasilkan satu angka di *feature map*.

Coba rumusnya untuk `padding=0`: (28 − 3 + 0) ÷ 1 + 1 = 26. Gambarnya mengecil menjadi 26 × 26. Dengan `padding=1`, ukurannya tetap
28 × 28. Karena itu semua `Conv2d` di model ini memakai `padding=1`, dan hanya `MaxPool2d` yang memperkecil gambar.

??? question "Kernel size, stride, dan padding: bayangkan kaca pembesar"
    Bayangkan kamu memeriksa foto besar lewat **kaca pembesar kotak**. Kamu menggesernya dari kiri ke kanan, lalu turun, sampai
    seluruh foto terperiksa.

    - **Kernel size**: seberapa besar kacanya.
    - **Stride**: seberapa jauh kaca digeser setiap kali.
    - **Padding**: bingkai kosong yang ditambahkan di sekeliling foto.

    **1. Kernel size: ukuran kaca.** `kernel_size=3` berarti model melihat 3 × 3 = 9 piksel sekaligus, lalu meringkasnya menjadi
    **satu angka**:

    ```text
    [# # #] .  .
    [# # #] .  .     → 1 angka
    [# # #] .  .
     .  .  .  .  .
     .  .  .  .  .
    ```

    Kernel kecil menangkap detail halus, sedangkan kernel besar melihat area yang lebih luas. Ukuran 3 paling umum dipakai.

    **2. Stride: jarak geser.** Contoh pada satu baris berisi 5 piksel, dengan kernel 3:

    ```text
    stride=1                   stride=2
    [# # #] .  .    → 1        [# # #] .  .    → 1
     . [# # #] .    → 2         .  . [# # #]   → 2
     .  . [# # #]   → 3

    hasil: 3 angka             hasil: 2 angka
    ```

    Semakin besar stride, semakin **kecil** hasilnya.

    **3. Padding: bingkai tambahan.** Tanpa padding, gambar 5 × 5 menyusut menjadi 3 × 3. Piksel di pinggir juga lebih jarang
    terperiksa daripada piksel di tengah. Dengan `padding=1`, satu lapis angka nol ditambahkan di sekelilingnya:

    ```text
    0 0 0 0 0 0 0
    0 # # # # # 0
    0 # # # # # 0
    0 # # # # # 0     5 × 5 menjadi 7 × 7
    0 # # # # # 0
    0 # # # # # 0
    0 0 0 0 0 0 0
    ```

    Setelah kernel 3 × 3 digeser dengan stride 1, hasilnya **tetap 5 × 5**.

    **Menghitung ukuran hasil.** Rumusnya (ukuran gambar − kernel + 2 × padding) ÷ stride + 1, dengan hasil bagi dibulatkan ke bawah.
    Untuk gambar 28 × 28 dengan kernel 3:

    | Padding | Stride | Hitungan | Hasil |
    |---|---|---|---|
    | 0 | 1 | (28 − 3 + 0) ÷ 1 + 1 | 26 × 26, menyusut |
    | 1 | 1 | (28 − 3 + 2) ÷ 1 + 1 | **28 × 28, tetap** |
    | 1 | 2 | (28 − 3 + 2) ÷ 2 + 1 | 14 × 14, separuhnya |

    Baris kedua adalah pengaturan `Conv2d` di Model V2. Jadi yang mengecilkan gambar hanya `MaxPool2d`: 28 → 14 → 7.

??? question "Masih bingung kernel size, stride, dan padding? Contoh dengan 5 angka"
    Lupakan gambar dulu, pakai satu baris berisi 5 angka: `1 2 3 4 5`. Tugasnya hanya menjumlahkan angka yang berdekatan.

    **Kernel size = berapa angka yang diambil sekali hitung.** Dengan kernel size 3, ambil 3 angka, jumlahkan, lalu geser 1 langkah:

    ```text
    [1  2  3] 4  5     → 1 + 2 + 3 = 6
     1 [2  3  4] 5     → 2 + 3 + 4 = 9
     1  2 [3  4  5]    → 3 + 4 + 5 = 12
    ```

    Hasilnya `6 9 12`. Dari 5 angka menjadi 3 angka.

    **Stride = berapa langkah gesernya.** Tadi bergeser 1 langkah. Dengan stride 2, geser 2 langkah:

    ```text
    [1  2  3] 4  5     → 6
     1  2 [3  4  5]    → 12
    ```

    Hasilnya `6 12`. Langkahnya lebih besar, jadi hasilnya lebih sedikit.

    **Padding = menambah angka 0 di pinggir.** Dengan padding 1, tambahkan satu angka 0 di kiri dan kanan, lalu geser 1 langkah:

    ```text
    [0  1  2] 3  4  5  0     → 3
     0 [1  2  3] 4  5  0     → 6
     0  1 [2  3  4] 5  0     → 9
     0  1  2 [3  4  5] 0     → 12
     0  1  2  3 [4  5  0]    → 9
    ```

    Hasilnya `3 6 9 12 9`. Awalnya 5 angka, hasilnya tetap 5 angka. Itulah gunanya padding: supaya ukurannya tidak menyusut.

    **Kembali ke gambar.** Gambar juga berisi angka, yaitu terang-gelapnya tiap piksel. Caranya sama, hanya saja kotaknya 3 × 3 dan
    bergeser ke kanan **dan** ke bawah. Bedanya, `Conv2d` mengalikan tiap angka dengan bobot dulu, baru menjumlahkannya (ditambah bias).

    **Coba sendiri.** Dengan angka `2 4 6 8`, kernel size 2, stride 2, tanpa padding, berapa hasilnya?

    ??? success "Jawaban"
        `6 14`, karena 2 + 4 = 6, lalu geser 2 langkah, 6 + 8 = 14.

??? question "Apa itu bobot di Conv2d?"
    Tiap angka dikalikan dengan bobotnya dulu, baru semua hasil kalinya dijumlahkan.

    **Bobot = seberapa penting tiap angka.** Contoh 5 angka tadi hanya menjumlahkan:

    ```text
    angka:   1   2   3
    hasil:   1 + 2 + 3 = 6
    ```

    `Conv2d` punya satu bobot untuk tiap posisi di kernel. Misalkan bobotnya `2 0 1`:

    ```text
    angka:   1     2     3
    bobot:   2     0     1
    kali:    2  +  0  +  3  =  5
    ```

    - Bobot 2: angka pertama dianggap penting, pengaruhnya digandakan.
    - Bobot 0: angka kedua diabaikan.
    - Bobot 1: angka ketiga dipakai apa adanya.

    Contoh yang hanya menjumlahkan sebenarnya sama dengan memakai bobot `1 1 1`.

    Setelah itu, `Conv2d` **menambahkan** satu angka lagi bernama **bias**. Kalau biasnya 1, hasilnya 5 + 1 = 6. Jadi bobot dikalikan,
    sedangkan bias ditambahkan.

    **Untuk apa bobot?** Supaya kernel bisa mencari pola tertentu. Bobot `-1 0 1`, misalnya, mencari perubahan dari gelap ke terang:

    ```text
    angka 5 5 5   →  -5 + 0 + 5 = 0    rata, tidak ada tepi
    angka 0 5 9   →   0 + 0 + 9 = 9    ada tepi
    ```

    Saat kernel digeser, bobotnya **tetap sama** di semua posisi. Karena itu, satu kernel mencari satu pola yang sama di seluruh gambar.
    Kernel 3 × 3 untuk gambar grayscale hanya punya 9 bobot dan 1 bias.

??? question "Dari mana nilai bobot?"
    Dari dua tahap: **awalnya acak, lalu diperbaiki oleh training**.

    **1. Awalnya acak.** Saat layer dibuat, PyTorch langsung mengisi bobotnya dengan angka acak yang kecil:

    ```python
    nn.Conv2d(in_channels=1, out_channels=10, kernel_size=3)
    ```

    Karena masih acak, tebakan modelnya pun masih ngawur. `torch.manual_seed(42)` membuat angka acaknya sama setiap kali kode
    dijalankan ulang dari awal.

    **2. Diperbaiki oleh training.** Contoh dengan satu bobot: inputnya 2, jawaban yang benar 6, dan model menghitung
    `input × bobot`. Misalkan bobot awalnya 1, lalu digeser perlahan:

    | Langkah | Bobot | Tebakan (2 × bobot) | Selisih dari 6 |
    |---|---|---|---|
    | 1 | 1 | 2 | 4 |
    | 2 | 2 | 4 | 2 |
    | 3 | 2,5 | 5 | 1 |
    | 4 | 2,75 | 5,5 | 0,5 |

    Bobotnya makin dekat ke 3, yaitu nilai yang benar karena 2 × 3 = 6. Tidak ada yang memberi tahu model angka 3 itu. Model
    menemukannya dari **kesalahannya sendiri**.

    **Di kode training**, tugasnya terbagi seperti ini:

    | Kode | Tugasnya |
    |---|---|
    | `y_pred = model(X)` | Menebak dengan bobot sekarang |
    | `loss = loss_fn(y_pred, y)` | Mengukur seberapa salah tebakannya |
    | `optimizer.zero_grad()` | Menghapus petunjuk dari putaran sebelumnya |
    | `loss.backward()` | Mencari petunjuk: tiap bobot perlu dinaikkan atau diturunkan |
    | `optimizer.step()` | **Mengubah bobotnya** sedikit |

    Langkah ini diulang untuk setiap batch gambar. Di Model V2, 7.740 angka (bobot dan bias) diperbaiki bersamaan dengan cara ini.

    **Melihat bobotnya sendiri.** Setelah `model_2` dibuat di bagian berikutnya, jalankan kode ini sebelum dan sesudah training.
    Angkanya akan berbeda:

    ```python
    print(model_2.conv_block_1[0].weight)
    ```

    Jadi, kita hanya menentukan **jumlah** bobotnya lewat `in_channels`, `out_channels`, dan `kernel_size`, sedangkan **nilainya**
    ditemukan oleh training.

??? question "Apa itu nn.MaxPool2d(2)?"
    `nn.MaxPool2d(2)` **mengecilkan gambar dengan hanya menyimpan angka terbesar** dari setiap kotak 2 × 2.

    **Contoh.** Gambar 4 × 4 dibagi menjadi empat kotak 2 × 2, lalu diambil angka terbesar dari tiap kotak (angkanya hanya contoh):

    ```text
    1  3 | 2  0
    5  2 | 1  4          5  4
    -----+-----    →     7  9
    0  7 | 9  6
    1  2 | 3  8
    ```

    | Kotak | Isinya | Terbesar |
    |---|---|---|
    | Kiri atas | 1, 3, 5, 2 | **5** |
    | Kanan atas | 2, 0, 1, 4 | **4** |
    | Kiri bawah | 0, 7, 1, 2 | **7** |
    | Kanan bawah | 9, 6, 3, 8 | **9** |

    Dari 16 angka tersisa 4. Tinggi dan lebarnya menjadi separuh.

    **Arti angka 2.** Angka itu adalah `kernel_size=2`, yaitu kotak 2 × 2. Stride-nya otomatis **ikut menjadi 2**, sehingga kotaknya
    tidak tumpang tindih. Ini berbeda dari `Conv2d`, yang stride bawaannya 1.

    **Dari mana angka yang dibandingkan?** Dari layer sebelumnya:

    ```text
    gambar → Conv2d → ReLU → MaxPool2d
    ```

    1. **Gambar** berisi angka terang-gelap tiap piksel.
    2. **Conv2d** mengalikannya dengan bobot, menjumlahkannya, lalu menambahkan bias.
    3. **ReLU** mengubah angka negatif menjadi 0.
    4. **MaxPool2d** mengambil yang terbesar dari tiap kotak 2 × 2.

    MaxPool tidak membuat angka baru. Ia hanya **memilih** dari angka yang sudah ada.

    **Mengapa ambil yang terbesar?** Setelah `Conv2d`, angka besar berarti pola yang dicari **ada** di sana. Jadi MaxPool menyimpan
    tanda terkuat dan membuang sisanya.

    **Apa gunanya?** Meringkas: gambar dibuat lebih kecil, tetapi tanda-tanda pentingnya tetap disimpan. Seperti merangkum buku dengan
    mencatat satu kalimat terpenting dari setiap halaman: catatannya jauh lebih tipis, tetapi inti ceritanya masih ada.

    **Guna 1: hitungan jauh lebih sedikit.** Ini jumlah angka yang masuk ke `nn.Linear` di Model V2:

    | | Ukuran akhir | Angka yang masuk |
    |---|---|---|
    | Tanpa MaxPool | 10 × 28 × 28 | 7.840 |
    | Dengan 2 MaxPool | 10 × 7 × 7 | **490** |

    Jumlahnya 16 kali lebih sedikit, jadi bobot di layer terakhir pun jauh lebih sedikit.

    **Guna 2: tidak mudah terganggu pergeseran kecil.** Misalkan angka 9 berarti "ada tepi lengan baju":

    ```text
    9  0              0  9
    0  0  → 9         0  0  → 9
    ```

    Tepinya bergeser satu piksel, tetapi hasilnya sama. Ini berlaku selama pergeserannya masih di dalam kotak yang sama.

    **Guna 3: layer berikutnya melihat area lebih luas.** Setelah dikecilkan, satu angka mewakili area 2 × 2. Kernel 3 × 3 berikutnya
    jadi mencakup bagian gambar asli yang lebih besar. Blok pertama cenderung menangkap garis dan tepi, lalu blok kedua menggabungkannya
    menjadi bentuk yang lebih besar, misalnya lengan atau kerah.

    Risikonya, sebagian detail posisi ikut hilang. MaxPool juga **tidak wajib**: ada CNN yang mengecilkan gambar dengan `Conv2d`
    ber-`stride=2`. MaxPool populer karena sederhana dan tidak punya bobot yang perlu dilatih.

    **Bedanya dengan Conv2d:**

    | | `Conv2d` | `MaxPool2d` |
    |---|---|---|
    | Tugas | Mencari pola | Meringkas hasilnya |
    | Cara | Kali bobot, lalu jumlahkan | Ambil yang terbesar |
    | Punya bobot? | Ya, dipelajari | **Tidak ada** |

    **Di Model V2**, ukurannya berubah seperti ini:

    ```text
    [1, 10, 28, 28]  → MaxPool2d(2) →  [1, 10, 14, 14]
    [1, 10, 14, 14]  → MaxPool2d(2) →  [1, 10, 7, 7]
    ```

    Jumlah channel **tetap 10**, karena tiap channel dikecilkan sendiri-sendiri. Dari sinilah `in_features` = 10 × 7 × 7 = 490.

Mereplikasi arsitektur yang sudah dikenal lalu mencobanya pada masalah sendiri adalah praktik yang sangat umum.

## Instance model

```python
torch.manual_seed(42)
model_2 = FashionMNISTModelV2(input_shape=1,     # jumlah color channel gambar kita (grayscale = 1)
                              hidden_units=10,   # sama seperti TinyVGG
                              output_shape=len(class_names)).to(device)
```

- `input_shape=1` karena gambar kita **grayscale** (satu channel). TinyVGG pada CNN Explainer memakai gambar berwarna, jadi inputnya 3.
- `hidden_units=10`, sama seperti TinyVGG.
- `output_shape=len(class_names)`: satu nilai per kelas.

Jika ada typo pada nama argumen (misalnya `out_channels` atau `kernel_size`), akan muncul error, jadi periksa ejaannya.
Menjalankan ini dengan nilai sementara `hidden_units * 0` pada `in_features` memunculkan peringatan bahwa tensor tanpa elemen tidak
melakukan operasi (*zero-element tensors*). Kita perbaiki nanti dengan nilai yang benar.

Kamu sudah menulis banyak kode. Sebagai bacaan, jelajahi CNN Explainer selama minimal 20 menit dan pelajari bagian
*Understanding Hyperparameters*, terutama **padding**, **kernel size**, dan **stride**. Itu membuat sub-bab berikutnya lebih mudah.

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan.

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
            nn.Linear(in_features=hidden_units * 0,  # nilai sementara, lihat sub-bab berikutnya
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
```

## Ringkasan

- `FashionMNISTModelV2` mereplikasi TinyVGG: dua blok konvolusi (Conv2d, ReLU, Conv2d, ReLU, MaxPool2d) dan satu classifier.
- `nn.Conv2d` punya hyperparameter `kernel_size`, `stride`, dan `padding`.
- `nn.MaxPool2d` mengambil nilai maksimum dari jendela dan tidak punya parameter yang dipelajari.
- Dua blok pertama mengekstrak fitur; classifier (`Flatten` + `Linear`) mengklasifikasikannya.
