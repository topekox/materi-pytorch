# Residual dan LayerNorm

## Learning objectives

- Memahami fungsi *residual connection*.
- Menghitung LayerNorm dengan tangan.
- Membedakan *post-norm* pada BERT dan *pre-norm* pada ViT.

## Residual connection

Setiap sublapisan tidak **mengganti** vektor, tetapi **menambahkan** perbaikan padanya:

$$
y = x + \text{sublapisan}(x)
$$

Bayangkan mengedit dokumen dengan catatan revisi, bukan menulis ulang dari awal. Jika sebuah lapisan belum berguna, ia
cukup menghasilkan angka mendekati nol, dan informasi lama tetap utuh.

Manfaat kedua terjadi saat *backward*. Turunan $x + f(x)$ terhadap $x$ adalah $1 + f'(x)$. Angka 1 itu memberi gradien jalan
langsung ke lapisan awal. Bandingkan jika setiap lapisan hanya meneruskan sebagian kecil gradien:

```python
turunan = 0.1          # turunan f(x) pada setiap lapisan, hanya contoh
lapisan = 12

print("Tanpa residual :", f"{turunan ** lapisan:.0e}")
print("Dengan residual:", round((1 + turunan) ** lapisan, 2))
```

```text title="Output"
Tanpa residual : 1e-12
Dengan residual: 3.14
```

Tanpa residual, gradien praktis lenyap sebelum sampai ke lapisan pertama. Contoh ini sangat disederhanakan, tetapi
menunjukkan mengapa jaringan yang dalam membutuhkannya.

Syaratnya, bentuk input dan output harus sama agar bisa dijumlahkan. Karena itu ukuran 768 dipertahankan di seluruh BERT.

## LayerNorm

Setelah banyak penjumlahan, skala angkanya bisa melebar. **LayerNorm** merapikan **setiap token** dengan rata-rata dan
variansinya sendiri:

$$
\text{LayerNorm}(x) = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta
$$

```python
def layer_norm(x, eps=1e-12):
    rata = sum(x) / len(x)
    var = sum((a - rata) ** 2 for a in x) / len(x)
    return [round((a - rata) / (var + eps) ** 0.5, 3) for a in x]

print(layer_norm([1.0, 2.0, 3.0, 4.0]))
print(layer_norm([100.0, 200.0, 300.0, 400.0]))
```

```text title="Output"
[-1.342, -0.447, 0.447, 1.342]
[-1.342, -0.447, 0.447, 1.342]
```

Skala input berbeda 100 kali, tetapi hasilnya sama. $\gamma$ dan $\beta$ adalah parameter yang dipelajari, masing-masing 768
angka, agar model dapat mengatur skalanya kembali jika perlu. Nilai awalnya 1 dan 0.

### Mengapa bukan BatchNorm?

| | BatchNorm | LayerNorm |
| --- | --- | --- |
| Rata-rata dihitung dari | seluruh contoh dalam batch | angka-angka milik satu token |
| Terpengaruh kalimat lain | ya | tidak |
| Terpengaruh `[PAD]` | ya | tidak |
| Training dan inference | caranya berbeda | caranya sama |

Panjang kalimat berbeda-beda dan batch berisi isian, sehingga LayerNorm lebih cocok untuk teks.

## Letaknya: post-norm

![BERT menaruh LayerNorm setelah penjumlahan, ViT sebelum sublapisan](../assets/images/bert-encoder-block.svg)

| | BERT (*post-norm*) | ViT (*pre-norm*) |
| --- | --- | --- |
| Rumus | $\text{LN}(x + f(x))$ | $x + f(\text{LN}(x))$ |
| Jalur residual | melewati LayerNorm | bersih dari awal sampai akhir |
| Training | lebih peka, sangat terbantu *warmup* | umumnya lebih stabil |
| LayerNorm tambahan di akhir | tidak perlu | perlu |

BERT mengikuti Transformer asli, yaitu *post-norm*. Model yang lebih baru umumnya memilih *pre-norm*.

!!! warning "Kode ViT tidak bisa langsung dipakai"
    `TransformerEncoderBlock` dari bab ViT memiliki jumlah parameter yang sama persis dengan encoder BERT, tetapi urutan
    LayerNorm-nya berbeda. Bobot BERT bisa dimuat ke dalamnya tanpa error, tetapi hasilnya salah.

## Dropout

Pada BERT, dropout 0,1 dipasang di tiga tempat: setelah embedding, pada bobot *attention*, dan pada keluaran tiap
sublapisan sebelum ditambahkan ke $x$. Dropout hanya aktif saat `model.train()`. Inilah sebabnya lupa memanggil
`model.eval()` membuat prediksi berubah-ubah.

## Latihan

Hitung LayerNorm dari `[2, 4]` dengan $\gamma = 1$ dan $\beta = 0$.

??? success "Jawaban"
    Rata-ratanya 3, variansinya 1, sehingga hasilnya $[-1, 1]$.

## Ringkasan

- Residual menambahkan perbaikan dan menjaga aliran gradien.
- LayerNorm merapikan angka per token, tanpa melihat token atau kalimat lain.
- BERT memakai *post-norm*: dijumlahkan dulu, baru dinormalkan.
