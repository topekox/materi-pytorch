# Memuat Bobot Asli

## Learning objectives

- Memuat bobot `bert-base-uncased` ke model buatan sendiri.
- Memetakan nama parameter antara dua model.
- Membuktikan bahwa kedua model menghasilkan angka yang sama.

## Ujian sebenarnya

Jumlah parameter yang sama belum membuktikan perhitungannya benar. Ujian yang lebih ketat: isi model kita dengan bobot BERT
asli, beri input yang sama, lalu bandingkan keluarannya. Jika letak LayerNorm, mask, atau pembaginya salah, hasilnya akan
berbeda.

## Melihat nama parameternya

```python
from transformers import BertModel

asli = BertModel.from_pretrained("bert-base-uncased").eval()
for nama in list(asli.state_dict())[:8]:
    print(nama)
```

Nama di Hugging Face lebih panjang, tetapi setiap bagiannya punya pasangan di model kita:

| Hugging Face | Model kita |
| --- | --- |
| `embeddings.word_embeddings` | `embedding.token` |
| `embeddings.position_embeddings` | `embedding.posisi` |
| `embeddings.token_type_embeddings` | `embedding.segmen` |
| `embeddings.LayerNorm` | `embedding.norm` |
| `encoder.layer.0.attention.self.query` | `encoder.0.attention.query` |
| `encoder.layer.0.attention.output.dense` | `encoder.0.attention.keluaran` |
| `encoder.layer.0.attention.output.LayerNorm` | `encoder.0.norm_attention` |
| `encoder.layer.0.intermediate.dense` | `encoder.0.ffn.lebar` |
| `encoder.layer.0.output.dense` | `encoder.0.ffn.sempit` |
| `encoder.layer.0.output.LayerNorm` | `encoder.0.norm_ffn` |
| `pooler.dense` | `pooler` |

## Mengubah nama

Penggantian dilakukan berurutan. Urutannya penting: `attention.output.dense` harus diganti **sebelum** `output.dense`, karena
yang kedua adalah bagian dari yang pertama.

```python
GANTI = [
    ("embeddings.word_embeddings", "embedding.token"),
    ("embeddings.position_embeddings", "embedding.posisi"),
    ("embeddings.token_type_embeddings", "embedding.segmen"),
    ("embeddings.LayerNorm", "embedding.norm"),
    ("encoder.layer.", "encoder."),
    ("attention.self.", "attention."),
    ("attention.output.dense", "attention.keluaran"),
    ("attention.output.LayerNorm", "norm_attention"),
    ("intermediate.dense", "ffn.lebar"),
    ("output.dense", "ffn.sempit"),
    ("output.LayerNorm", "norm_ffn"),
    ("pooler.dense", "pooler"),
]

def ubah_nama(nama):
    for lama, baru in GANTI:
        nama = nama.replace(lama, baru)
    return nama

for contoh in ["embeddings.word_embeddings.weight",
               "encoder.layer.0.attention.self.query.weight",
               "encoder.layer.0.attention.output.dense.bias",
               "encoder.layer.11.output.LayerNorm.weight"]:
    print(ubah_nama(contoh))
```

```text title="Output"
embedding.token.weight
encoder.0.attention.query.weight
encoder.0.attention.keluaran.bias
encoder.11.norm_ffn.weight
```

## Memuat

```python
bobot = {ubah_nama(n): p for n, p in asli.state_dict().items()
         if not n.endswith("position_ids")}

kita = ModelBERT(KonfigBERT()).eval()
print(kita.load_state_dict(bobot, strict=True))
```

```text title="Output"
<All keys matched successfully>
```

`strict=True` membuat PyTorch menolak jika ada satu nama saja yang kurang atau berlebih. Beberapa versi pustaka menyimpan
`position_ids`, yang bukan parameter, sehingga kita menyaringnya.

## Membandingkan

```python
import torch
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
batch = tokenizer(["The snake has venom.", "Hello!"], padding=True, return_tensors="pt")

with torch.inference_mode():
    dari_asli = asli(**batch)
    per_token, ringkasan, _ = kita(batch["input_ids"], batch["token_type_ids"],
                                   batch["attention_mask"])

token_asli = batch["attention_mask"].bool()
selisih = (per_token - dari_asli.last_hidden_state)[token_asli].abs().max()
print("Selisih terbesar:", selisih.item())
print("Ringkasan sama  :", torch.allclose(ringkasan, dari_asli.pooler_output, atol=1e-4))
```

Selisihnya diharapkan sangat kecil, sekitar ketelitian `float32`, dan baris kedua menampilkan `True`. Angka pastinya
bergantung pada perangkat dan versi pustaka. Vektor `[PAD]` tidak dibandingkan karena memang tidak dipakai.

## Jika hasilnya berbeda

| Gejala | Kemungkinan penyebab |
| --- | --- |
| Selisih besar pada semua token | urutan LayerNorm salah (*pre-norm*) |
| Selisih kecil tetapi nyata, misalnya 0,001 | `eps` LayerNorm atau jenis GELU berbeda |
| Berubah setiap dijalankan | lupa memanggil `.eval()` |
| Hanya kalimat pendek yang salah | mask tidak sampai ke encoder |

Cara mencarinya: bandingkan keluaran **embedding** dulu, lalu encoder pertama, dan seterusnya. Lapisan pertama yang berbeda
adalah letak kesalahannya.

## Latihan

Apa yang terjadi jika pasangan `("output.dense", "ffn.sempit")` dipindahkan ke urutan pertama?

??? success "Jawaban"
    `attention.output.dense` ikut berubah menjadi `attention.ffn.sempit`. Nama itu tidak ada di model kita, sehingga
    `load_state_dict` menampilkan error tentang *missing keys* dan *unexpected keys*.

## Ringkasan

- Bobot BERT asli bisa dimuat ke model buatan sendiri setelah namanya disesuaikan.
- Membandingkan keluaran adalah bukti yang lebih kuat daripada jumlah parameter.
- Jika berbeda, periksa lapis demi lapis dari embedding.
