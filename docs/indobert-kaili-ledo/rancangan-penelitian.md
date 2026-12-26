# Rancangan Penelitian

## Learning objectives

- Merumuskan pertanyaan penelitian.
- Memahami model A (*baseline*) dan model B (usulan).
- Mengetahui apa yang harus dibuat sama agar perbandingan adil.

## Pertanyaan penelitian

> Apakah melanjutkan *pre-training* IndoBERT dengan teks Kaili Ledo meningkatkan macro F1 pada analisis sentimen
> bahasa Kaili Ledo, dibandingkan IndoBERT tanpa adaptasi?

**Hipotesis**: model yang diadaptasi memperoleh macro F1 lebih tinggi. Hipotesis boleh saja tidak terbukti, dan hasil
itu tetap layak dilaporkan.

## Dua model

```mermaid
flowchart TD
    I[IndoBERT] --> A[Model A: fine-tuning langsung]
    I --> M[Masked language modeling dengan teks Ledo]
    M --> B[Model B: fine-tuning]
    A --> E[Evaluasi pada data uji yang sama]
    B --> E
```

| | Model A | Model B |
| --- | --- | --- |
| Bobot awal | IndoBERT | IndoBERT |
| Belajar dari teks Ledo tanpa label | tidak | ya |
| Data berlabel untuk *fine-tuning* | sama | sama |
| Data uji | sama | sama |

## Agar perbandingan adil

Hanya **satu hal** yang boleh berbeda, yaitu adaptasi. Samakan:

- model dasar dan tokenizer,
- data latih, validasi, dan uji,
- *learning rate*, *batch size*, jumlah epoch,
- daftar *seed*.

## Urutan kerja

1. Kumpulkan, bersihkan, dan bagi data.
2. Buat label untuk data sentimen.
3. Jalankan model A.
4. Adaptasi IndoBERT, lalu jalankan model B.
5. Evaluasi, bandingkan, dan analisis kesalahan.

## Latihan

Tulis ulang pertanyaan penelitian di atas untuk tugas NER. Metrik apa yang akan kamu pakai?

## Ringkasan

- Model A adalah pembanding, model B adalah usulan.
- Satu-satunya perbedaan keduanya adalah adaptasi dengan teks Ledo.
- Tetapkan metrik dan aturan sebelum melihat hasil.
