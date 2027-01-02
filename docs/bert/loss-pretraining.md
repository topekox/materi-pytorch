# Loss Pre-Training

## Learning objectives

- Menggabungkan *loss* MLM dan NSP.
- Menghitung *loss* awal yang wajar sebagai pemeriksaan.
- Menjalankan satu langkah pre-training.

## Dua loss dijumlahkan

$$
\mathcal{L} = \mathcal{L}_{\text{MLM}} + \mathcal{L}_{\text{NSP}}
$$

Keduanya *cross-entropy*. Bedanya hanya pilihannya: MLM memilih satu dari 30.522 token, NSP memilih satu dari dua label.

```mermaid
flowchart LR
    I["Pasangan kalimat<br/>sebagian disembunyikan"] --> M["ModelBERT"]
    M -->|"[B, L, 768]"| A["KepalaMLM"] --> LA["Loss MLM<br/>hanya token terpilih"]
    M -->|"[B, 768]"| B["Kepala NSP"] --> LB["Loss NSP"]
    LA --> S(("+")) --> T["Backward"]
    LB --> S
```

## Cross-entropy pada satu token

*Loss* untuk satu tebakan adalah $-\ln(p)$, dengan $p$ peluang yang diberikan model pada jawaban benar.

```python
from math import log

for p in [0.9, 0.5, 0.1, 0.01]:
    print(f"peluang jawaban benar {p:4} -> loss {-log(p):.3f}")
```

```text title="Output"
peluang jawaban benar  0.9 -> loss 0.105
peluang jawaban benar  0.5 -> loss 0.693
peluang jawaban benar  0.1 -> loss 2.303
peluang jawaban benar 0.01 -> loss 4.605
```

Makin yakin pada jawaban benar, makin kecil *loss*-nya. Yakin pada jawaban yang salah dihukum berat.

## Berapa loss awal yang wajar?

Model yang baru dibuat kira-kira menebak rata untuk semua pilihan. Dari situ kita tahu angka yang **seharusnya** muncul:

```python
V = 30522
print("MLM  :", round(log(V), 2))
print("NSP  :", round(log(2), 2))
print("Total:", round(log(V) + log(2), 2))
```

```text title="Output"
MLM  : 10.33
NSP  : 0.69
Total: 11.02
```

Periksa *loss* pada langkah pertama. Jika jauh lebih besar, misalnya 50, nilai awal bobotnya kemungkinan terlalu besar. Jika
jauh lebih kecil, misalnya 2, kemungkinan jawabannya bocor: label -100 terlupa.

## Model untuk pre-training

```python
import torch.nn.functional as F

class ModelPreTraining(nn.Module):
    def __init__(self, k: KonfigBERT):
        super().__init__()
        self.bert = ModelBERT(k)
        self.mlm = KepalaMLM(k, self.bert.embedding.token)
        self.nsp = nn.Linear(k.hidden_size, 2)

    def forward(self, input_ids, token_type_ids=None, attention_mask=None,
                label_mlm=None, label_nsp=None):
        per_token, ringkasan, _ = self.bert(input_ids, token_type_ids, attention_mask)
        skor_mlm = self.mlm(per_token)           # [B, L, V]
        skor_nsp = self.nsp(ringkasan)           # [B, 2]

        loss = None
        if label_mlm is not None:
            loss = F.cross_entropy(skor_mlm.view(-1, skor_mlm.shape[-1]),
                                   label_mlm.view(-1), ignore_index=-100)
            if label_nsp is not None:
                loss = loss + F.cross_entropy(skor_nsp, label_nsp)
        return loss, skor_mlm, skor_nsp
```

`cross_entropy` mengharapkan bentuk `[jumlah, kelas]`, sehingga batch dan panjang diratakan dulu: `[B, L, V]` menjadi
`[B × L, V]`. Posisi berlabel -100 dilewati otomatis, lalu *loss* dirata-ratakan hanya atas token terpilih.

## Satu langkah

```python
konfig = KonfigBERT()
model = ModelPreTraining(konfig)
print(jumlah_parameter(model))
```

```text title="Output"
110106428
```

Inilah angka **110 juta** di paper: badan BERT 109.482.240, kepala MLM 622.650, dan kepala NSP 1.538. Embedding yang dipakai
bersama hanya dihitung sekali.

```python
ids = torch.randint(1000, 30000, (4, 32))
ids[:, 0], ids[:, 15], ids[:, -1] = 101, 102, 102
segmen = torch.zeros_like(ids)
segmen[:, 16:] = 1
label_nsp = torch.tensor([0, 1, 0, 1])

masukan, label_mlm = buat_soal_mlm(ids, mask_id=103, vocab_size=30522,
                                   id_khusus=[0, 101, 102])
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)

model.train()
loss, skor_mlm, skor_nsp = model(masukan, segmen, label_mlm=label_mlm, label_nsp=label_nsp)
optimizer.zero_grad()
loss.backward()
optimizer.step()

print(skor_mlm.shape, skor_nsp.shape)
```

```text title="Output"
torch.Size([4, 32, 30522]) torch.Size([4, 2])
```

Nilai `loss` bergantung pada bobot awal yang acak, tetapi seharusnya berada di sekitar 11, sesuai perkiraan di atas.

## Latihan

Setelah lama dilatih, *loss* MLM sebuah model menjadi 2,0. Kira-kira berapa peluang yang diberikan pada jawaban benar?

??? success "Jawaban"
    $e^{-2} \approx 0{,}135$, yaitu sekitar 13,5%. Untuk pilihan sebanyak 30.522 token, itu jauh lebih baik daripada menebak
    acak. Angka ini adalah rata-rata geometris, bukan akurasi.

## Ringkasan

- *Loss* pre-training adalah jumlah *loss* MLM dan NSP.
- *Loss* awal yang wajar sekitar $\ln(30.522) + \ln(2) \approx 11$.
- Dengan kedua kepala, modelnya memiliki sekitar 110 juta parameter, seperti di paper.
