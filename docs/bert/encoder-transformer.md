# Encoder Transformer

## Learning objectives

- Membedakan encoder dan decoder.
- Memahami mengapa BERT hanya memakai encoder.
- Mengenal isi satu encoder secara garis besar.

## Transformer asli punya dua bagian

Transformer awalnya dibuat untuk **penerjemahan**. Ada dua pekerjaan di sana: memahami kalimat asal, lalu menulis
terjemahannya.

![Transformer asli memakai encoder dan decoder, BERT hanya encoder, GPT hanya decoder](../assets/images/bert-keluarga-transformer.svg)

| | Encoder | Decoder |
| --- | --- | --- |
| Pekerjaan | membaca dan memahami | menulis kata demi kata |
| Boleh melihat | seluruh kalimat | hanya kata yang sudah ditulis |
| Keluaran | satu vektor per token | kata berikutnya |
| Contoh model | BERT | GPT |

## Mengapa BERT cukup dengan encoder?

Tugas yang dituju BERT adalah memahami teks: menentukan sentimen, mengenali nama orang, mencari jawaban di dalam paragraf.
Seluruh teksnya sudah tersedia sejak awal, sehingga tidak ada alasan menutup sebagian kalimat.

Konsekuensinya, BERT **tidak cocok untuk menulis** teks panjang. Ia tidak pernah dilatih melanjutkan kalimat dari kiri ke
kanan.

## Isi satu encoder

Satu encoder terdiri atas dua sublapisan:

1. **Multi-head self-attention**: token saling bertukar informasi.
2. **Feed-forward**: tiap token mengolah informasi yang baru diterimanya, sendiri-sendiri.

Keduanya dibungkus *residual connection* dan *LayerNorm* supaya jaringan yang dalam tetap bisa dilatih.

```mermaid
flowchart LR
    X["Vektor token<br/>[B, L, 768]"] --> A["Self-attention<br/>bertukar informasi"]
    A --> N1["Tambah x,<br/>LayerNorm"]
    N1 --> F["Feed-forward<br/>mengolah sendiri"]
    F --> N2["Tambah input,<br/>LayerNorm"]
    N2 --> Y["Vektor token baru<br/>[B, L, 768]"]
```

Bayangkan sebuah rapat. *Self-attention* adalah sesi diskusi: semua orang saling mendengarkan. *Feed-forward* adalah waktu
berpikir masing-masing setelah diskusi. BERT base mengulang putaran ini **12 kali**.

## Mengapa ditumpuk?

Bentuk input dan output encoder sama, yaitu `[B, L, 768]`, sehingga encoder bisa disusun berlapis. Di lapisan pertama, "bisa"
baru membaca vektor asli kata-kata lain. Di lapisan kedua, kata-kata lain itu sudah memuat konteksnya masing-masing. Makin
dalam, makin kaya hubungan yang dapat dibentuk.

Ukuran model pada kedua paper:

| | Transformer asli | BERT base | BERT large |
| --- | --- | --- | --- |
| Lapisan encoder | 6 | 12 | 24 |
| Ukuran vektor | 512 | 768 | 1024 |
| Jumlah head | 8 | 12 | 16 |
| Ukuran feed-forward | 2048 | 3072 | 4096 |

Ada dua pola yang mudah diingat: ukuran *feed-forward* selalu **4 kali** ukuran vektor, dan tiap head selalu berukuran
**64** (misalnya 768 / 12).

## Latihan

Untuk tiap tugas, mana yang lebih alami: encoder atau decoder?

1. Menandai email sebagai spam atau bukan.
2. Membuat puisi dari satu kalimat pembuka.
3. Mencari nama kota di dalam berita.

??? success "Jawaban"
    1. Encoder, karena seluruh email sudah tersedia dan keluarannya satu label.
    2. Decoder, karena teks baru ditulis kata demi kata.
    3. Encoder, karena tiap token pada teks yang sudah ada diberi label.

## Ringkasan

- Encoder memahami teks utuh, decoder menulis kata demi kata.
- BERT adalah tumpukan encoder saja.
- Satu encoder berisi *self-attention* (bertukar informasi) dan *feed-forward* (mengolah sendiri).
