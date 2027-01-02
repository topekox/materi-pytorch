# Konfigurasi BERT

## Learning objectives

- Mengumpulkan semua pengaturan model di satu tempat.
- Mengenal isi `config.json` milik BERT.
- Menyiapkan konfigurasi besar dan kecil.

## Mulai membangun

Semua bagian sudah kita kenal. Sekarang kita merakitnya dengan PyTorch, dari bawah ke atas:

```mermaid
flowchart BT
    K["Konfigurasi"] --> E["EmbeddingBERT"]
    K --> A["AttentionBERT"]
    K --> F["FeedForwardBERT"]
    A --> N["EncoderBERT"]
    F --> N
    E --> M["ModelBERT"]
    N -->|"× 12"| M
    M --> P["ModelPreTraining<br/>MLM + NSP"]
```

Tujuannya bukan menggantikan pustaka siap pakai, melainkan memastikan tidak ada bagian yang masih menjadi kotak hitam.
Buktinya nanti: jumlah parameternya harus **sama persis** dengan BERT asli, dan bobot aslinya harus bisa dimuat.

## Kelas konfigurasi

```python
from dataclasses import dataclass

@dataclass
class KonfigBERT:
    vocab_size: int = 30522
    hidden_size: int = 768
    num_layers: int = 12
    num_heads: int = 12
    intermediate_size: int = 3072
    max_position: int = 512
    type_vocab_size: int = 2
    dropout: float = 0.1
    layer_norm_eps: float = 1e-12
    pad_token_id: int = 0

    def __post_init__(self):
        if self.hidden_size % self.num_heads != 0:
            raise ValueError("hidden_size harus habis dibagi num_heads")

    @property
    def head_size(self):
        return self.hidden_size // self.num_heads

konfig = KonfigBERT()
print(konfig.hidden_size, konfig.num_heads, konfig.head_size)
```

```text title="Output"
768 12 64
```

`@dataclass` membuatkan `__init__` secara otomatis, dan `__post_init__` memeriksa nilainya. Kesalahan jumlah head langsung
ketahuan di sini, bukan saat *forward pass*.

## Arti setiap nilai

| Nama | Nama di `config.json` | Arti |
| --- | --- | --- |
| `vocab_size` | `vocab_size` | jumlah token yang dikenal |
| `hidden_size` | `hidden_size` | ukuran vektor tiap token |
| `num_layers` | `num_hidden_layers` | jumlah encoder |
| `num_heads` | `num_attention_heads` | jumlah head |
| `intermediate_size` | `intermediate_size` | lebar *feed-forward* |
| `max_position` | `max_position_embeddings` | panjang teks maksimum |
| `type_vocab_size` | `type_vocab_size` | jumlah segmen |
| `dropout` | `hidden_dropout_prob`, `attention_probs_dropout_prob` | peluang dropout |
| `layer_norm_eps` | `layer_norm_eps` | pengaman pembagian dengan nol |
| `pad_token_id` | `pad_token_id` | ID token isian |

Setiap model di Hugging Face memiliki berkas `config.json` berisi nilai-nilai ini. Membacanya adalah cara tercepat mengetahui
ukuran sebuah model tanpa mengunduh bobotnya.

!!! note "eps bukan angka sepele"
    Nilai bawaan `nn.LayerNorm` adalah `1e-5`, sedangkan BERT memakai `1e-12`. Jika dibiarkan, model tetap berjalan, tetapi
    hasilnya sedikit berbeda dari aslinya.

## Tiga ukuran

```python
base = KonfigBERT()
large = KonfigBERT(hidden_size=1024, num_layers=24, num_heads=16, intermediate_size=4096)
mini = KonfigBERT(vocab_size=100, hidden_size=64, num_layers=2, num_heads=4,
                  intermediate_size=256, max_position=32)

for nama, k in [("base", base), ("large", large), ("mini", mini)]:
    print(f"{nama:5} head_size={k.head_size} rasio_ffn={k.intermediate_size // k.hidden_size}")
```

```text title="Output"
base  head_size=64 rasio_ffn=4
large head_size=64 rasio_ffn=4
mini  head_size=16 rasio_ffn=4
```

Konfigurasi `mini` akan berguna untuk mencoba training tanpa GPU. Kodenya tetap sama, hanya angkanya yang berbeda.

## Latihan

Buat konfigurasi dengan `hidden_size=768` dan `num_heads=10`. Apa yang terjadi?

??? success "Jawaban"
    Muncul `ValueError: hidden_size harus habis dibagi num_heads`.

## Ringkasan

- Semua ukuran model dikumpulkan dalam satu kelas konfigurasi.
- Nama-namanya sepadan dengan isi `config.json`.
- Dengan kode yang sama, kita bisa membuat BERT base, large, atau mini.
