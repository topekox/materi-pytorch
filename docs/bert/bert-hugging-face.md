# BERT di Hugging Face

## Learning objectives

- Memuat BERT siap pakai.
- Menghubungkan keluarannya dengan model buatan sendiri.
- Memilih kelas `Auto` yang sesuai dengan tugas.

## Memuat model

```python
import torch
from transformers import AutoModel, AutoTokenizer

nama = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(nama)
bert = AutoModel.from_pretrained(nama).eval()

batch = tokenizer(["Hello, my dog is cute", "Hello"], padding=True, return_tensors="pt")
with torch.inference_mode():
    keluaran = bert(**batch, output_hidden_states=True)

print(keluaran.last_hidden_state.shape)
print(keluaran.pooler_output.shape)
print(len(keluaran.hidden_states))
```

```text title="Output"
torch.Size([2, 8, 768])
torch.Size([2, 768])
13
```

Semuanya sudah kamu kenal:

| Hugging Face | Model kita |
| --- | --- |
| `last_hidden_state` | `per_token` |
| `pooler_output` | `ringkasan` |
| `hidden_states[0]` | keluaran `EmbeddingBERT` |
| `hidden_states[1]` sampai `[12]` | keluaran tiap `EncoderBERT` |

## Membaca konfigurasinya

```python
k = bert.config
print(k.num_hidden_layers, k.hidden_size, k.num_attention_heads, k.intermediate_size)
print(k.vocab_size, k.max_position_embeddings, k.hidden_act, k.layer_norm_eps)
```

```text title="Output"
12 768 12 3072
30522 512 gelu 1e-12
```

Sama dengan nilai bawaan `KonfigBERT`.

## Satu badan, banyak kelas

| Kelas | Kepala | Bentuk keluaran |
| --- | --- | --- |
| `AutoModel` | tanpa kepala | `[B, L, 768]` |
| `AutoModelForMaskedLM` | MLM | `[B, L, 30522]` |
| `AutoModelForSequenceClassification` | klasifikasi | `[B, kelas]` |
| `AutoModelForTokenClassification` | label tiap token | `[B, L, label]` |
| `AutoModelForQuestionAnswering` | awal dan akhir | dua kali `[B, L]` |

Semuanya memakai badan yang sama. Jika kamu memuat BERT dasar ke kelas klasifikasi, muncul peringatan bahwa bobot
`classifier` baru dibuat. Itu wajar, karena kepalanya memang belum dilatih.

!!! warning "Kepala acak tetap memberi jawaban"
    Model dengan kepala yang belum dilatih tidak menimbulkan error. Ia tetap mengeluarkan label, tetapi isinya tebakan.
    Jangan memakai hasilnya sebelum *fine-tuning*.

## Memilih checkpoint

| Nama | Keterangan |
| --- | --- |
| `bert-base-uncased` | bahasa Inggris, huruf kecil |
| `bert-base-cased` | bahasa Inggris, huruf besar dipertahankan |
| `bert-large-uncased` | 24 encoder |
| `bert-base-multilingual-cased` | 104 bahasa, termasuk bahasa Indonesia |

Model *multilingual* bisa langsung membaca teks Indonesia, tetapi satu vocabulary dibagi untuk 104 bahasa. Kata Indonesia lebih
sering pecah menjadi kepingan kecil. Model khusus seperti IndoBERT memberikan seluruh vocabulary-nya untuk bahasa Indonesia.

Kamu bisa membandingkannya sendiri:

```python
kalimat = "Pelayanannya menyenangkan sekali"
for nama in ["bert-base-uncased", "bert-base-multilingual-cased", "indolem/indobert-base-uncased"]:
    print(nama, AutoTokenizer.from_pretrained(nama).tokenize(kalimat))
```

Hitung jumlah kepingan dari tiap model. Makin sedikit, makin besar kemungkinan model mengenal katanya secara utuh.

## Latihan

Kelas apa yang dipakai untuk (a) menandai nama orang, dan (b) mengambil vektor kalimat?

??? success "Jawaban"
    (a) `AutoModelForTokenClassification`. (b) `AutoModel`, lalu ambil vektor `[CLS]` atau rata-rata vektor tokennya.

## Ringkasan

- `AutoModel` memberi vektor, sedangkan kelas `AutoModelFor...` menambahkan kepala.
- Keluarannya sepadan dengan model yang kita bangun sendiri.
- Untuk teks Indonesia, pilih model yang vocabulary-nya sesuai.
