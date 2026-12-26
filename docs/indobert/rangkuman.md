# Rangkuman

## Learning objectives

- Meninjau kembali seluruh alur bab.
- Mengetahui langkah berikutnya.

## Satu halaman

```mermaid
flowchart TD
    A["Kalimat"] --> B["WordPiece"]
    B --> C["CLS dan SEP ditambahkan"]
    C --> D["Truncation, padding, attention mask"]
    D --> E["IndoBERT, hasil pre-training MLM"]
    E --> F["Vektor CLS"]
    F --> G["Classifier"]
    G --> H["Negatif, netral, positif"]
```

| Bagian | Yang perlu diingat |
| --- | --- |
| Dasar NLP | teks menjadi token, lalu ID. Isian ditandai dengan *attention mask* |
| Konsep BERT | konteks dua arah, belajar lewat MLM, `[CLS]` untuk klasifikasi |
| Hugging Face | `datasets`, `AutoTokenizer`, `AutoModelForSequenceClassification`, `Trainer` |
| Fine-tuning | 2e-5, AdamW, *warmup* sekitar 10%, macro F1, bobot kelas |

## Daftar periksa

- [ ] Tokenizer dan model berasal dari nama yang sama.
- [ ] `max_length` dipilih dari data latih.
- [ ] Data dibagi sebelum *oversampling*.
- [ ] Langkah *warmup* dihitung dari jumlah data.
- [ ] Metrik utama adalah macro F1.
- [ ] Data uji hanya dipakai sekali di akhir.
- [ ] Nama lengkap IndoBERT ditulis dan papernya disitasi.

## Langkah berikutnya

Bab [IndoBERT untuk Kaili Ledo](../indobert-kaili-ledo/index.md) memakai semua dasar ini untuk penelitian pada bahasa daerah
yang datanya sedikit.

## Ringkasan

- IndoBERT menyediakan pemahaman bahasa, dan data berlabel mengajarkan tugasnya.
- *Fine-tuning* yang baik mengubah model sedikit demi sedikit dan dinilai dengan jujur.
