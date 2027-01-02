# Kode Model BERT

## Learning objectives

- Menumpuk encoder menjadi model BERT yang utuh.
- Memahami fungsi *pooler*.
- Mengatur nilai awal bobot seperti BERT.

## Pooler

Banyak tugas memerlukan satu vektor per kalimat. BERT mengambil vektor `[CLS]` dari encoder terakhir, lalu melewatkannya ke
satu layer linear dan aktivasi **tanh**. Bagian ini disebut **pooler**.

```mermaid
flowchart LR
    A["Encoder terakhir<br/>[B, L, 768]"] -->|"ambil posisi 0"| B["Vektor [CLS]<br/>[B, 768]"]
    B --> C["Linear 768 → 768"] --> D["Tanh"] --> E["pooler_output<br/>[B, 768]"]
```

Pooler dilatih lewat tugas NSP saat pre-training. Keluarannya selalu di antara -1 dan 1 karena tanh.

## Model utuh

![Embedding, dua belas encoder, lalu keluaran per token dan pooler](../assets/images/bert-arsitektur.svg)

```python
class ModelBERT(nn.Module):
    def __init__(self, k: KonfigBERT):
        super().__init__()
        self.konfig = k
        self.embedding = EmbeddingBERT(k)
        self.encoder = nn.ModuleList([EncoderBERT(k) for _ in range(k.num_layers)])
        self.pooler = nn.Linear(k.hidden_size, k.hidden_size)
        self.apply(self._nilai_awal)

    def _nilai_awal(self, modul):
        if isinstance(modul, (nn.Linear, nn.Embedding)):
            nn.init.normal_(modul.weight, mean=0.0, std=0.02)
        if isinstance(modul, nn.Linear) and modul.bias is not None:
            nn.init.zeros_(modul.bias)
        if isinstance(modul, nn.Embedding) and modul.padding_idx is not None:
            with torch.no_grad():
                modul.weight[modul.padding_idx].zero_()

    def forward(self, input_ids, token_type_ids=None, attention_mask=None):
        if attention_mask is None:
            attention_mask = (input_ids != self.konfig.pad_token_id).long()
        mask = attention_mask[:, None, None, :]              # [B, 1, 1, L]

        x = self.embedding(input_ids, token_type_ids)
        semua_bobot = []
        for lapisan in self.encoder:
            x, bobot = lapisan(x, mask)
            semua_bobot.append(bobot)

        ringkasan = torch.tanh(self.pooler(x[:, 0]))
        return x, ringkasan, semua_bobot
```

## Bagian yang perlu diperhatikan

**`nn.ModuleList`** wajib dipakai untuk menyimpan encoder. Jika memakai `list` biasa, parameternya tidak terdaftar: tidak
ikut pindah ke GPU dan tidak ikut dilatih.

**Setiap encoder dibuat baru** dalam perulangan. Menulis `[EncoderBERT(k)] * 12` menghasilkan 12 penunjuk ke encoder yang
**sama**, sehingga parameternya hanya sebanyak satu encoder.

**Nilai awal 0,02** mengikuti `initializer_range` pada `config.json`. Nilai awal yang kecil menjaga skor *attention* tidak
terlalu besar di awal training. Secara bawaan `nn.Embedding` memakai simpangan baku 1, jauh lebih besar.

**Mask dihitung sekali** lalu dipakai oleh semua encoder.

## Menjalankannya

```python
model = ModelBERT(KonfigBERT()).eval()

input_ids = torch.tensor([[101, 7592, 1010, 2026, 3899, 2003, 10140, 102],
                          [101, 7592, 102, 0, 0, 0, 0, 0]])

with torch.inference_mode():
    per_token, ringkasan, bobot = model(input_ids)

print(per_token.shape)
print(ringkasan.shape)
print(len(bobot), bobot[0].shape)
```

```text title="Output"
torch.Size([2, 8, 768])
torch.Size([2, 768])
12 torch.Size([2, 12, 8, 8])
```

| Keluaran | Bentuk | Dipakai untuk |
| --- | --- | --- |
| `per_token` | `[B, L, 768]` | MLM, pengenalan nama, tanya jawab |
| `ringkasan` | `[B, 768]` | NSP, klasifikasi kalimat |
| `bobot` | 12 × `[B, 12, L, L]` | pemeriksaan dan visualisasi |

Di Hugging Face, dua keluaran pertama bernama `last_hidden_state` dan `pooler_output`.

## Uji: padding tidak mengubah hasil

```python
pendek = torch.tensor([[101, 7592, 102]])

with torch.inference_mode():
    a, _, _ = model(pendek)
    b, _, _ = model(input_ids[1:])           # kalimat sama, ditambah 5 [PAD]

print(torch.allclose(a[0], b[0, :3], atol=1e-5))
```

```text title="Output"
True
```

Kalimat yang sama menghasilkan vektor yang sama, dengan atau tanpa isian. Artinya mask bekerja di seluruh 12 encoder.

!!! note "Model ini belum tahu apa-apa"
    Bentuknya benar, tetapi bobotnya masih acak. Vektornya belum bermakna sampai kita melatihnya atau memuat bobot yang
    sudah terlatih.

## Latihan

Ubah `nn.ModuleList([...])` menjadi `[EncoderBERT(k) for ...]`. Berapa jumlah parameter yang terhitung?

??? success "Jawaban"
    Hanya embedding dan pooler: 23.837.184 + 590.592 = 24.427.776. Encoder tidak terdaftar sebagai bagian model.

## Ringkasan

- BERT adalah embedding, 12 encoder, dan pooler.
- Keluarannya satu vektor per token dan satu vektor ringkasan dari `[CLS]`.
- `nn.ModuleList` memastikan semua encoder terdaftar dan dilatih.
