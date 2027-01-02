# Kode Encoder

## Learning objectives

- Menulis *feed-forward* dan satu encoder BERT.
- Memasang residual dan LayerNorm dengan urutan *post-norm*.
- Membandingkan jumlah parameternya dengan encoder ViT.

## Feed-forward

```python
class FeedForwardBERT(nn.Module):
    def __init__(self, k: KonfigBERT):
        super().__init__()
        self.lebar = nn.Linear(k.hidden_size, k.intermediate_size)
        self.aktivasi = nn.GELU()
        self.sempit = nn.Linear(k.intermediate_size, k.hidden_size)

    def forward(self, x):
        return self.sempit(self.aktivasi(self.lebar(x)))
```

## Satu encoder

```python
class EncoderBERT(nn.Module):
    """Attention dan feed-forward, masing-masing dengan residual dan LayerNorm."""
    def __init__(self, k: KonfigBERT):
        super().__init__()
        self.attention = AttentionBERT(k)
        self.norm_attention = nn.LayerNorm(k.hidden_size, eps=k.layer_norm_eps)
        self.ffn = FeedForwardBERT(k)
        self.norm_ffn = nn.LayerNorm(k.hidden_size, eps=k.layer_norm_eps)
        self.dropout = nn.Dropout(k.dropout)

    def forward(self, x, mask=None):
        perbaikan, bobot = self.attention(x, mask)
        x = self.norm_attention(x + self.dropout(perbaikan))    # post-norm

        perbaikan = self.ffn(x)
        x = self.norm_ffn(x + self.dropout(perbaikan))          # post-norm
        return x, bobot
```

Setiap sublapisan mengikuti pola yang sama: hitung perbaikan, dropout, tambahkan ke `x`, lalu LayerNorm.

Bandingkan dengan blok ViT:

=== "BERT (post-norm)"

    ```python
    x = norm(x + dropout(attention(x)))
    ```

=== "ViT (pre-norm)"

    ```python
    x = x + dropout(attention(norm(x)))
    ```

## Memeriksa

```python
encoder = EncoderBERT(konfig).eval()
x = torch.rand(2, 4, 768)

y, bobot = encoder(x)
print(y.shape)
print(jumlah_parameter(encoder))
```

```text title="Output"
torch.Size([2, 4, 768])
7087872
```

Angka **7.087.872** mungkin terasa tidak asing. Itu sama persis dengan satu
[blok encoder ViT-Base](../pytorch-paper-replicating/blok-encoder.md). Arsitekturnya memang hampir sama, hanya letak
LayerNorm-nya yang berbeda.

| Bagian | Hitungan | Parameter |
| --- | --- | --- |
| Attention | 4 × (768 × 768 + 768) | 2.362.368 |
| LayerNorm pertama | 2 × 768 | 1.536 |
| Feed-forward | (768 × 3.072 + 3.072) + (3.072 × 768 + 768) | 4.722.432 |
| LayerNorm kedua | 2 × 768 | 1.536 |
| **Total** | | **7.087.872** |

## Bukti post-norm bekerja

Karena LayerNorm menjadi langkah terakhir, keluaran tiap token harus memiliki rata-rata sekitar 0 dan variansi sekitar 1:

```python
print(torch.allclose(y.mean(dim=-1), torch.zeros(2, 4), atol=1e-4))
print(torch.allclose(y.var(dim=-1, unbiased=False), torch.ones(2, 4), atol=1e-3))
```

```text title="Output"
True
True
```

Ini berlaku pada model yang baru dibuat, karena $\gamma = 1$ dan $\beta = 0$. Setelah training, nilainya tidak harus begitu.

## Encoder bawaan PyTorch

Hal yang sama bisa dibuat dengan satu kelas bawaan:

```python
bawaan = nn.TransformerEncoderLayer(
    d_model=768, nhead=12, dim_feedforward=3072, dropout=0.1,
    activation="gelu", layer_norm_eps=1e-12,
    batch_first=True,
    norm_first=False,        # False = post-norm seperti BERT
)
print(jumlah_parameter(bawaan))
```

```text title="Output"
7087872
```

Dua argumen yang sering terlupa adalah `batch_first=True` (bawaannya `False`) dan `norm_first`. Pada bab ViT, nilainya `True`.

## Latihan

Berapa parameter untuk 24 encoder BERT large, dengan ukuran vektor 1.024 dan *feed-forward* 4.096?

??? success "Jawaban"
    Attention: 4 × (1.024 × 1.024 + 1.024) = 4.198.400. Feed-forward: (1.024 × 4.096 + 4.096) + (4.096 × 1.024 + 1.024) =
    8.393.728. Dua LayerNorm: 4.096. Satu encoder 12.596.224, dan 24 encoder 302.309.376.

## Ringkasan

- Encoder BERT adalah *attention* dan *feed-forward*, masing-masing diikuti residual dan LayerNorm.
- Satu encoder memiliki 7.087.872 parameter, sama dengan blok ViT-Base.
- `nn.TransformerEncoderLayer` dengan `norm_first=False` setara dengan encoder BERT.
