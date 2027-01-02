# Menuju IndoBERT

## Learning objectives

- Mengetahui apa yang sama dan berbeda antara BERT dan IndoBERT.
- Memprediksi jumlah parameter IndoBERT dari konfigurasinya.
- Menyiapkan diri untuk bab berikutnya.

## Mengapa BERT bahasa Inggris tidak cukup?

Ada tiga hal yang tidak cocok untuk teks Indonesia:

1. **Vocabulary**: kata Indonesia pecah menjadi kepingan kecil yang tidak bermakna.
2. **Embedding**: kepingan itu dipelajari dari konteks bahasa Inggris.
3. **Pola kalimat**: encoder belajar tata bahasa Inggris, bukan imbuhan dan susunan kalimat Indonesia.

*Fine-tuning* dengan beberapa ribu kalimat tidak cukup untuk memperbaiki ketiganya. Yang diperlukan adalah pre-training baru.

## Yang sama dan yang berbeda

| | BERT base | IndoBERT (IndoLEM) | IndoBERT base (IndoNLU) |
| --- | --- | --- | --- |
| Encoder, vektor, head | 12, 768, 12 | sama | sama |
| Vocabulary | 30.522 | 31.923 | 30.522 |
| Data | 3,3 miliar kata, Inggris | lebih dari 220 juta kata, Indonesia | sekitar 4 miliar kata, Indonesia |
| Tugas pre-training | MLM dan NSP | MLM saja | MLM; datanya disiapkan dengan format NSP |
| Langkah | 1 juta | 2,4 juta | dua fase: 128 lalu 512 token |

Arsitekturnya sama. Artinya, **semua yang kamu pelajari di bab ini berlaku untuk IndoBERT**: embedding, *attention*, encoder,
kepala, dan batas 512 token.

## Memprediksi jumlah parameter

Karena arsitekturnya sama, rumus kita bisa langsung dipakai. Cukup ganti ukuran vocabulary:

```python
def parameter_bert(V, H=768, lapisan=12, F=3072):
    embedding = (V + 512 + 2) * H + 2 * H
    encoder = 4 * (H * H + H) + (H * F + F) + (F * H + H) + 4 * H
    return embedding + lapisan * encoder + H * H + H

bert, indolem = parameter_bert(30522), parameter_bert(31923)
print("BERT base         :", bert)
print("IndoBERT (IndoLEM):", indolem)
print("Selisih           :", indolem - bert, "=", 31923 - 30522, "token x 768")
```

```text title="Output"
BERT base         : 109482240
IndoBERT (IndoLEM): 110558208
Selisih           : 1075968 = 1401 token x 768
```

Jika konfigurasinya memang seperti tabel di atas, `AutoModel.from_pretrained("indolem/indobert-base-uncased")` akan memiliki
jumlah parameter yang sama. Coba periksa sendiri dengan `jumlah_parameter`.

## Pengaruh tanpa NSP

IndoBERT dari IndoLEM dilatih tanpa NSP, sehingga **pooler tidak ikut terlatih** saat pre-training. Untuk *fine-tuning* ini
bukan masalah, karena pooler ikut dilatih bersama kepalanya. Untuk mengambil fitur tanpa *fine-tuning*, hindari `pooler_output`.
Pakai rata-rata `last_hidden_state`.

## Peta ke bab berikutnya

| Yang sudah dipahami di sini | Kelanjutannya di bab IndoBERT |
| --- | --- |
| Tokenisasi dan WordPiece | [AutoTokenizer](../indobert/autotokenizer.md) dengan teks Indonesia |
| Kepala klasifikasi | [Model Klasifikasi](../indobert/model-klasifikasi.md) |
| Pengaturan *fine-tuning* | [Learning Rate](../indobert/learning-rate.md), [AdamW](../indobert/adamw.md), [Warmup](../indobert/warmup.md) |
| Satu langkah training | [Skrip Lengkap](../indobert/skrip-lengkap.md) |

Bagian dasar di bab IndoBERT akan terasa seperti pengulangan singkat. Kamu boleh membacanya cepat, lalu fokus pada Hugging Face
dan praktik *fine-tuning*.

## Latihan

Bolehkah memakai tokenizer `bert-base-uncased` dengan bobot IndoBERT dari IndoNLU? Ukuran vocabulary keduanya sama-sama 30.522.

??? success "Jawaban"
    Tidak. Ukurannya kebetulan sama, tetapi isinya berbeda. Setiap ID menunjuk ke kata yang lain, sehingga model menerima
    input yang kacau **tanpa error**. Tokenizer dan model harus selalu dari nama yang sama.

## Ringkasan

- IndoBERT adalah arsitektur BERT dengan vocabulary dan data Indonesia.
- Perhitungan parameter, bentuk tensor, dan batasannya sama.
- Langkah berikutnya: memakai IndoBERT untuk analisis sentimen.
