# Arsitektur BERT

## Learning objectives

- Mengenal susunan BERT.
- Memahami peran `[CLS]` pada klasifikasi.

## Susunan

**BERT** (*Bidirectional Encoder Representations from Transformers*) adalah tumpukan **encoder** transformer.
*Bidirectional* berarti tiap token melihat konteks di kiri **dan** kanan.

```mermaid
flowchart TD
    A[Token ID] --> B[Embedding token, posisi, segmen]
    B --> C[Encoder 1]
    C --> D[... encoder berikutnya]
    D --> E[Encoder terakhir]
    E --> F[Vektor CLS]
    F --> G[Classifier]
    G --> H[negatif / netral / positif]
```

Tiap encoder berisi *multi-head self-attention* dan jaringan *feed-forward*, masing-masing disertai *residual
connection* dan *layer normalization*. Strukturnya sejenis dengan [encoder pada ViT](../pytorch-paper-replicating/blok-encoder.md).

## Ukuran BERT base

| Bagian | Nilai |
| --- | --- |
| Jumlah encoder | 12 |
| Ukuran vektor | 768 |
| Jumlah head | 12 |
| Panjang maksimum | 512 token |

## Peran CLS dan SEP

`[CLS]` berada di posisi pertama. Setelah melewati semua encoder, vektornya merangkum kalimat dan diberikan ke
**classifier** (layer linear). `[SEP]` menandai batas kalimat.

```text
[CLS] kalimat pertama [SEP] kalimat kedua [SEP]
```

## Dari logit ke label

Classifier mengeluarkan satu angka (*logit*) per kelas, lalu [softmax](../pytorch-classification/logit-softmax.md)
mengubahnya menjadi probabilitas. Contoh: logit $[2, 1, 0]$ menjadi kira-kira $[0{,}665,\ 0{,}245,\ 0{,}090]$.

## Ringkasan

- BERT adalah tumpukan encoder yang membaca dua arah.
- Vektor `[CLS]` dipakai untuk klasifikasi teks.
