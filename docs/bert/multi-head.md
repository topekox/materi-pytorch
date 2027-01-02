# Multi-Head Attention

## Learning objectives

- Memahami mengapa *attention* dijalankan beberapa kali.
- Mengikuti perubahan bentuk tensor saat dibagi menjadi head.
- Mengetahui bahwa jumlah head tidak mengubah jumlah parameter.

## Satu head tidak cukup

Dalam satu kalimat ada banyak jenis hubungan sekaligus. Pada "Ani membeli ikan karena **ia** lapar":

- "ia" merujuk ke "Ani";
- "membeli" berkaitan dengan "ikan";
- "karena" menghubungkan dua bagian kalimat.

Satu head hanya menghasilkan satu set bobot per token, dan softmax membuatnya harus berbagi. **Multi-head** memberi model
beberapa set bobot yang berjalan berdampingan.

![Input 768 dibagi menjadi 12 head berukuran 64, lalu digabung kembali](../assets/images/bert-multi-head.svg)

## Dibagi, bukan digandakan

Vektor 768 angka **dipecah** menjadi 12 bagian berukuran 64. Setiap head bekerja pada 64 angka, lalu hasilnya disambung
kembali menjadi 768.

| Tahap | Bentuk |
| --- | --- |
| Input | `[B, L, 768]` |
| Setelah Linear Q, K, V | `[B, L, 768]` |
| Dipecah per head | `[B, L, 12, 64]` |
| Head dipindah ke depan | `[B, 12, L, 64]` |
| Skor dan bobot | `[B, 12, L, L]` |
| Dikali value | `[B, 12, L, 64]` |
| Digabung kembali | `[B, L, 768]` |
| Linear output | `[B, L, 768]` |

```python
import torch

B, L, H, head = 2, 5, 768, 12
x = torch.rand(B, L, H)

dipecah = x.view(B, L, head, H // head)
dipindah = dipecah.transpose(1, 2)
digabung = dipindah.transpose(1, 2).reshape(B, L, H)

print(dipecah.shape)
print(dipindah.shape)
print(torch.equal(x, digabung))
```

```text title="Output"
torch.Size([2, 5, 12, 64])
torch.Size([2, 12, 5, 64])
True
```

Head dipindah ke depan agar perkalian matriks berjalan pada dua dimensi terakhir, `[L, 64]`. PyTorch memperlakukan dimensi
di depannya sebagai batch, sehingga 12 head dihitung sekaligus tanpa perulangan.

!!! warning "Kesalahan yang sering terjadi"
    `x.view(B, head, L, 64)` menghasilkan bentuk yang benar tetapi **isinya salah**: angka dari token yang berbeda
    tercampur. Pecah dulu dimensi terakhir, baru pindahkan dengan `transpose`.

## Linear output

Setelah disambung, angka 1 sampai 64 hanya memuat hasil head 1, angka 65 sampai 128 hasil head 2, dan seterusnya. Satu layer
linear terakhir **mencampur** temuan semua head.

## Jumlah parameternya tetap

```python
def parameter_attention(H, head):
    d = H // head
    per_head = 3 * (H * d + d)      # Q, K, V beserta bias
    return head * per_head + (H * H + H)

for head in [1, 4, 12]:
    print(head, "head:", parameter_attention(768, head))
```

```text title="Output"
1 head: 2362368
4 head: 2362368
12 head: 2362368
```

Menambah head tidak menambah parameter karena ukuran tiap head mengecil. Yang berubah adalah cara membaginya: banyak sudut
pandang yang sempit atau sedikit sudut pandang yang lebar. Syaratnya, 768 harus habis dibagi jumlah head.

## Apakah tiap head punya tugas khusus?

Peneliti menemukan beberapa head yang polanya mudah dikenali, misalnya memperhatikan token tetangga atau `[SEP]`. Namun tidak
ada yang menetapkan pembagian tugas itu, dan banyak head tidak punya arti yang jelas bagi manusia.

!!! note "Hati-hati menafsirkan bobot"
    Paper *Attention is not Explanation* (2019) menunjukkan bahwa bobot *attention* sering tidak berkorelasi dengan ukuran
    lain tentang pentingnya sebuah kata. Gambar bobot membantu belajar, tetapi bukan bukti mengapa model mengambil
    keputusan.

## Latihan

Bolehkah BERT base memakai 10 head?

??? success "Jawaban"
    Tidak dengan vektor 768, karena 768 / 10 bukan bilangan bulat. Pilihan yang mungkin antara lain 1, 2, 3, 4, 6, 8, 12,
    dan 16.

## Ringkasan

- Multi-head menjalankan beberapa *attention* pada potongan vektor yang berbeda.
- BERT base memakai 12 head berukuran 64, lalu mencampurnya dengan satu layer linear.
- Jumlah head tidak mengubah jumlah parameter.
