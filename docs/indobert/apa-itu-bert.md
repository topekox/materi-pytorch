# Apa itu BERT

## Learning objectives

- Memahami arti nama BERT.
- Memahami mengapa konteks dua arah penting.
- Mengenal susunan umum model BERT.

## Arti namanya

**BERT** adalah singkatan dari *Bidirectional Encoder Representations from Transformers*.

| Kata | Arti |
| --- | --- |
| Bidirectional | melihat konteks kiri **dan** kanan |
| Encoder | bagian transformer yang membaca dan memahami input |
| Representations | hasilnya berupa vektor yang mewakili makna |
| Transformers | arsitektur yang dipakai |

## Mengapa dua arah?

Perhatikan kata "bisa":

- "Ular itu punya **bisa** yang mematikan."
- "Dia **bisa** berenang sejak kecil."

Untuk mengetahui artinya, kita membaca kata di kiri dan kanannya. BERT melakukan hal yang sama. Hasilnya, kata yang sama
mendapat **vektor berbeda** pada kalimat yang berbeda. Ini disebut representasi kontekstual.

## Alur di dalam BERT

```mermaid
flowchart TD
    A["ID token"] --> B["Embedding<br/>token + posisi + segmen"]
    B --> C["Encoder 1"]
    C --> D["Encoder 2 ... 11"]
    D --> E["Encoder 12"]
    E --> F["Satu vektor 768 angka per token"]
```

1. **Embedding** mengubah tiap ID menjadi vektor. Informasi posisi ditambahkan agar urutan kata diketahui.
2. **Encoder** membuat token saling bertukar informasi lewat *self-attention*.
3. Setelah 12 encoder, tiap token memiliki vektor yang sudah memuat konteks kalimatnya.

## Self-attention secara singkat

Pada setiap encoder, tiap token bertanya: "token mana yang penting untuk memahami saya?" Token yang relevan mendapat bobot
besar, lalu informasinya dicampurkan. Pada contoh pertama, "bisa" diharapkan memberi bobot besar pada "ular".

Hitungannya sudah dibahas di [Multi-Head Attention](../pytorch-paper-replicating/multi-head-attention.md). Encoder pada
Vision Transformer dan BERT memakai gagasan yang sama. Bedanya, ViT menerima potongan gambar dan BERT menerima token.

## Bentuk tensor

Untuk 8 kalimat dengan panjang 32 token pada BERT base:

| Tahap | Bentuk |
| --- | --- |
| `input_ids` | `[8, 32]` |
| Setelah embedding | `[8, 32, 768]` |
| Setelah 12 encoder | `[8, 32, 768]` |

## Yang bisa dan tidak bisa

BERT dirancang untuk **memahami** teks, misalnya klasifikasi dan pengenalan nama. Ia tidak dirancang untuk **menulis**
teks panjang seperti chatbot.

## Ringkasan

- BERT membaca konteks dari dua arah.
- Kata yang sama bisa punya vektor berbeda sesuai kalimatnya.
- BERT base terdiri dari 12 encoder dengan vektor berukuran 768.
