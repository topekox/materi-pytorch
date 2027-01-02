# Masked Language Modeling

## Learning objectives

- Memahami cara kerja kepala MLM.
- Menjelaskan *weight tying* antara input dan output.
- Membaca percobaan paper tentang aturan 80/10/10.

## Tugas utamanya

Model kita sudah benar, tetapi bobotnya masih acak. Pengetahuan bahasa BERT berasal dari **masked language modeling**: 15%
token dipilih, sebagian besar disembunyikan, lalu model menebak token aslinya.

![Kata kopi diganti MASK, BERT menebaknya dari konteks dua arah](../assets/images/bert-mlm.svg)

Pengantar yang lebih ringkas ada di [Masked Language Modeling pada bab IndoBERT](../indobert/masked-language-modeling.md).
Di sini kita melihat mekanismenya.

## Apa yang dipelajari dari menebak kata?

Setiap tebakan memerlukan jenis pengetahuan yang berbeda:

| Kalimat | Yang perlu diketahui |
| --- | --- |
| "Mereka `[MASK]` ke sekolah kemarin." | tata bahasa: posisi ini butuh kata kerja |
| "Ibu kota Indonesia adalah `[MASK]`." | fakta |
| "Makanannya dingin dan pelayannya kasar. Saya `[MASK]`." | nada dan perasaan |
| "Ani lapar, lalu `[MASK]` makan." | kata ganti merujuk ke siapa |

Tidak ada yang mengajarkan tata bahasa secara terpisah. Semua dipelajari karena berguna untuk menebak.

## Kepala MLM

Encoder menghasilkan vektor 768 angka. Kepala MLM mengubahnya menjadi **satu skor untuk setiap token di vocabulary**.

```mermaid
flowchart LR
    A["Vektor token<br/>768"] --> B["Linear<br/>768 → 768"] --> C["GELU"] --> D["LayerNorm"]
    D --> E["Linear<br/>768 → 30.522"] --> F["Skor tiap<br/>token"]
```

```python
class KepalaMLM(nn.Module):
    def __init__(self, k: KonfigBERT, embedding_token: nn.Embedding):
        super().__init__()
        self.ubah = nn.Linear(k.hidden_size, k.hidden_size)
        self.aktivasi = nn.GELU()
        self.norm = nn.LayerNorm(k.hidden_size, eps=k.layer_norm_eps)
        self.keluaran = nn.Linear(k.hidden_size, k.vocab_size)
        self.keluaran.weight = embedding_token.weight      # weight tying

    def forward(self, x):
        return self.keluaran(self.norm(self.aktivasi(self.ubah(x))))

model = ModelBERT(KonfigBERT())
kepala = KepalaMLM(model.konfig, model.embedding.token)
print(kepala(torch.rand(2, 8, 768)).shape)
```

```text title="Output"
torch.Size([2, 8, 30522])
```

## Weight tying

Perhatikan baris `self.keluaran.weight = embedding_token.weight`. Layer terakhir memakai **tabel yang sama** dengan embedding
token di awal model.

Masuk akal jika dilihat begini: embedding menjawab "token ini vektornya apa?", sedangkan kepala MLM menjawab kebalikannya,
"vektor ini paling mirip token apa?". Skor setiap token adalah *dot product* antara vektor hasil dan baris embedding token
tersebut.

```python
V, H = 30522, 768
print("Tanpa berbagi, tambahan parameter:", V * H)
print("Dengan berbagi, hanya bias       :", V)
```

```text title="Output"
Tanpa berbagi, tambahan parameter: 23440896
Dengan berbagi, hanya bias       : 30522
```

Lebih dari 23 juta parameter dihemat, dan embedding mendapat gradien dari dua arah sekaligus.

## Mengapa 80/10/10?

Paper BERT mencoba beberapa campuran. Angka di bawah adalah hasil pada data pengembangan (Table 8, Lampiran C.2).

| `[MASK]` | Tetap | Acak | MNLI | NER, *fine-tuning* | NER, *feature extraction* |
| --- | --- | --- | --- | --- | --- |
| 80% | 10% | 10% | 84,2 | 95,4 | 94,9 |
| 100% | 0% | 0% | 84,3 | 94,9 | 94,0 |
| 80% | 0% | 20% | 84,1 | 95,2 | 94,6 |
| 80% | 20% | 0% | 84,4 | 95,2 | 94,7 |
| 0% | 20% | 80% | 83,7 | 94,8 | 94,6 |
| 0% | 0% | 100% | 83,6 | 94,9 | 94,6 |

Yang terlihat dari tabel:

- *Fine-tuning* cukup tahan terhadap pilihan campuran. Selisihnya kecil.
- Selalu memakai `[MASK]` paling merugikan saat vektornya dipakai langsung tanpa *fine-tuning* (kolom terakhir), karena
  `[MASK]` tidak pernah muncul pada pemakaian nyata.
- Hanya memakai token acak lebih buruk pada MNLI.

Porsi "tetap" mungkin tampak aneh, karena jawabannya terlihat. Gunanya agar vektor token biasa tetap mewakili token itu
sendiri. Model tidak tahu token mana yang tetap, yang acak, atau yang asli, sehingga ia harus memeriksa semuanya.

## Kelemahan MLM

- Hanya 15% token yang memberi sinyal belajar pada tiap langkah, sehingga pre-training memerlukan banyak langkah.
- Token tersembunyi ditebak **sendiri-sendiri**. Jika dua kata berdampingan disembunyikan, tebakan yang satu tidak
  memperhitungkan tebakan yang lain.
- Jika hanya kepingan `##nya` yang disembunyikan, menebaknya terlalu mudah. Varian *whole word masking* menyembunyikan
  seluruh kepingan satu kata sekaligus.

## Latihan

Mengapa 15%, bukan 80%?

??? success "Jawaban"
    Jika terlalu banyak yang disembunyikan, konteks yang tersisa tidak cukup untuk menebak. Jika terlalu sedikit, sinyal
    belajarnya kurang untuk setiap langkah yang mahal. Angka 15% adalah titik tengahnya.

## Ringkasan

- Kepala MLM mengubah vektor token menjadi skor untuk seluruh vocabulary.
- Bobot keluarannya dipakai bersama dengan embedding token.
- Campuran 80/10/10 terutama membantu saat vektor BERT dipakai tanpa *fine-tuning*.
