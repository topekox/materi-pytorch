# Rencana Bab

## Learning objectives

- Mengetahui apa yang akan dibangun di bab ini.
- Melihat hubungan antara dasar NLP, BERT, Hugging Face, dan *fine-tuning*.
- Mengenal istilah yang sering muncul.

## Apa yang akan dibangun?

Kita akan membuat model yang membaca ulasan berbahasa Indonesia, lalu menentukan sentimennya: **negatif**, **netral**,
atau **positif**. Modelnya tidak dibuat dari nol. Kita memakai **IndoBERT**, yang sudah belajar dari banyak teks
Indonesia, lalu melatihnya sebentar untuk tugas kita.

## Empat bagian, satu alur

```mermaid
flowchart LR
    A["Kalimat"] --> B["1. Dasar NLP<br/>kalimat menjadi angka"]
    B --> C["2. Konsep BERT<br/>angka menjadi makna"]
    C --> D["Label sentimen"]
    E["3. Hugging Face<br/>alat untuk menulis kodenya"] -.-> B
    E -.-> C
    F["4. Fine-tuning<br/>cara melatihnya"] -.-> C
```

| Bagian | Pertanyaan yang dijawab |
| --- | --- |
| Dasar NLP | Bagaimana kalimat bisa masuk ke model? |
| Konsep BERT | Apa yang terjadi di dalam model, dan dari mana pengetahuannya? |
| Hugging Face | Pustaka apa yang dipakai, dan bagaimana kodenya? |
| Praktik fine-tuning | Bagaimana melatihnya tanpa merusak pengetahuan lama? |

## Hubungan dengan materi sebelumnya

Kamu sudah mengenal hampir semua polanya. Yang berubah hanya jenis datanya.

| Computer vision | NLP dengan IndoBERT |
| --- | --- |
| Gambar | Kalimat |
| Piksel menjadi tensor | Token menjadi ID, lalu tensor |
| Resize agar ukuran sama | *Padding* dan *truncation* |
| EfficientNet pre-trained | IndoBERT pre-trained |
| Mengganti classifier | Mengganti classifier |

Jika istilah *pre-trained* masih asing, baca dulu
[Apa itu Transfer Learning](../pytorch-transfer-learning/apa-itu-transfer-learning.md).

## Kamus kecil

| Istilah | Arti singkat |
| --- | --- |
| Token | potongan teks terkecil yang dibaca model |
| Vocabulary | daftar token yang dikenal model |
| Pre-training | belajar bahasa secara umum dari teks yang sangat banyak |
| Fine-tuning | melatih lagi model itu untuk satu tugas khusus |
| Logit | angka mentah keluaran model, sebelum menjadi probabilitas |

Tidak perlu dihafal. Semuanya dijelaskan lagi saat dipakai.

## Ringkasan

- Tujuan bab: *fine-tuning* IndoBERT untuk analisis sentimen.
- Alurnya: kalimat, token, ID, model, label.
- Polanya sama dengan *transfer learning* pada gambar.
