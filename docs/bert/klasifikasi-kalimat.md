# Klasifikasi Kalimat

## Learning objectives

- Menambahkan kepala klasifikasi pada BERT.
- Memahami klasifikasi pasangan kalimat.
- Menulis satu langkah *fine-tuning*.

## Rumusnya

Ambil vektor $C$ dari `[CLS]`, kalikan dengan matriks baru $W$ berukuran jumlah kelas × 768, lalu terapkan softmax:

$$
p = \text{softmax}(C W^\top)
$$

$W$ adalah satu-satunya parameter baru. Sisanya sudah terlatih.

## Kodenya

```python
class BERTKlasifikasi(nn.Module):
    def __init__(self, bert: ModelBERT, jumlah_kelas: int):
        super().__init__()
        self.bert = bert
        self.dropout = nn.Dropout(bert.konfig.dropout)
        self.kepala = nn.Linear(bert.konfig.hidden_size, jumlah_kelas)
        nn.init.normal_(self.kepala.weight, std=0.02)
        nn.init.zeros_(self.kepala.bias)

    def forward(self, input_ids, token_type_ids=None, attention_mask=None):
        _, ringkasan, _ = self.bert(input_ids, token_type_ids, attention_mask)
        return self.kepala(self.dropout(ringkasan))

model = BERTKlasifikasi(ModelBERT(KonfigBERT()), jumlah_kelas=3)
logit = model(torch.randint(1000, 30000, (4, 16)))
print(logit.shape)
print(jumlah_parameter(model.kepala))
```

```text title="Output"
torch.Size([4, 3])
2307
```

Dalam pemakaian nyata, `ModelBERT` diisi dulu dengan bobot terlatih, seperti di [Memuat Bobot Asli](bobot-asli.md).

## Satu langkah fine-tuning

```python
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)

input_ids = torch.randint(1000, 30000, (4, 16))
label = torch.tensor([0, 2, 1, 2])

model.train()
logit = model(input_ids)
loss = loss_fn(logit, label)
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

Ini persis pola klasifikasi *multiclass* yang sudah kamu kenal. *Loss* awalnya sekitar $\ln(3) \approx 1{,}1$, karena kepalanya
masih acak. Jika jauh lebih besar, periksa nilai awal kepala dan labelnya.

## Weight decay tidak untuk semua parameter

Implementasi BERT mengecualikan **bias** dan **LayerNorm** dari *weight decay*. Keduanya mengatur pergeseran dan skala, sehingga
menariknya ke nol tidak membantu mengurangi *overfitting*.

```python
tanpa, dengan = [], []
for nama, p in model.named_parameters():
    if nama.endswith("bias") or "norm" in nama:
        tanpa.append(p)
    else:
        dengan.append(p)

optimizer = torch.optim.AdamW([
    {"params": dengan, "weight_decay": 0.01},
    {"params": tanpa, "weight_decay": 0.0},
], lr=2e-5)
```

`Trainer` dari Hugging Face melakukan hal serupa secara otomatis.

## Pasangan kalimat

Kodenya **tidak berubah**. Yang berbeda hanya inputnya:

```text
[CLS] cara memasak nasi [SEP] bagaimana menanak nasi [SEP]
  0    0      0     0     0       1         1      1    1
```

Karena kedua kalimat diolah bersama, setiap kata di A bisa langsung memperhatikan setiap kata di B, sejak encoder pertama.
"Memasak" dapat dicocokkan dengan "menanak". Ini jauh lebih kaya daripada mengolah keduanya terpisah lalu membandingkan dua
vektor.

Kekurangannya adalah biaya. Mencari pasangan paling mirip di antara 10.000 kalimat berarti memeriksa setiap pasangan:

```python
n = 10_000
print(n * (n - 1) // 2, "pasangan")
```

```text title="Output"
49995000 pasangan
```

Paper Sentence-BERT memperkirakan ini memakan waktu sekitar 65 jam dengan BERT. Dengan membuat satu vektor per kalimat,
waktunya turun menjadi sekitar 5 detik.

## CLS atau rata-rata?

Sebagai ganti `[CLS]`, kita bisa merata-ratakan semua vektor token. Isian **tidak boleh** ikut dihitung:

```python
def rata_rata(per_token, attention_mask):
    m = attention_mask.unsqueeze(-1).float()         # [B, L, 1]
    return (per_token * m).sum(dim=1) / m.sum(dim=1)

per_token = torch.tensor([[[1., 1.], [3., 3.], [9., 9.]]])
mask = torch.tensor([[1, 1, 0]])
print(rata_rata(per_token, mask))
```

```text title="Output"
tensor([[2., 2.]])
```

Vektor `[9, 9]` milik isian diabaikan. Untuk *fine-tuning*, keduanya umumnya memberi hasil yang berdekatan. Tanpa
*fine-tuning*, rata-rata biasanya pilihan awal yang lebih aman.

## Latihan

Untuk tugas menentukan **beberapa** topik sekaligus pada satu berita, apa yang perlu diubah?

??? success "Jawaban"
    Kepalanya tetap Linear 768 → jumlah topik, tetapi *loss*-nya menjadi `nn.BCEWithLogitsLoss` dan labelnya berupa deretan
    0 dan 1 bertipe `float`. Setiap topik diputuskan sendiri dengan sigmoid, bukan softmax.

## Ringkasan

- Klasifikasi hanya menambahkan satu layer linear di atas vektor `[CLS]`.
- Pasangan kalimat memakai kode yang sama dengan input berbeda.
- Bias dan LayerNorm sebaiknya tidak dikenai *weight decay*.
