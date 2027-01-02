# Rencana Bab

## Learning objectives

- Mengetahui apa yang akan dipahami dan dibangun di bab ini.
- Melihat hubungan bab ini dengan materi Vision Transformer dan IndoBERT.
- Mengenal notasi bentuk tensor yang dipakai.

## Mengapa membahas BERT dulu?

IndoBERT adalah **BERT yang dilatih dengan teks Indonesia**. Arsitekturnya sama; yang berbeda adalah data dan
vocabulary-nya. Jadi, memahami BERT berarti memahami bagian terbesar dari IndoBERT.

Kamu bisa saja langsung memakai IndoBERT lewat pustaka siap pakai. Masalahnya muncul ketika hasilnya tidak sesuai harapan:
mengapa kalimat panjang terpotong, mengapa *learning rate* harus kecil, mengapa dua kalimat yang mirip mendapat vektor
yang jauh. Jawabannya ada di dalam model, dan itulah yang dibuka di bab ini.

## Alur bab

```mermaid
flowchart LR
    A["1. Latar<br/>mengapa BERT ada"] --> B["2. Input<br/>token menjadi vektor"]
    B --> C["3. Attention<br/>dihitung dengan tangan"]
    C --> D["4. Membangun BERT<br/>dengan PyTorch"]
    D --> E["5. Pre-training<br/>MLM dan NSP"]
    E --> F["6. Fine-tuning<br/>empat jenis tugas"]
    F --> G["7. Praktik<br/>dan batasannya"]
```

| Bagian | Pertanyaan yang dijawab |
| --- | --- |
| Latar | Apa yang kurang dari model sebelum BERT? |
| Input | Apa yang sebenarnya diterima encoder pertama? |
| Attention | Bagaimana satu kata mengambil informasi dari kata lain? |
| Membangun BERT | Bisakah kita menulisnya sendiri, dengan jumlah parameter yang persis sama? |
| Pre-training | Dari mana pengetahuan bahasanya berasal? |
| Fine-tuning | Bagaimana satu model dipakai untuk banyak tugas? |
| Praktik | Bagaimana memakainya, dan kapan sebaiknya tidak? |

## Yang sudah kamu punya

Banyak bagian BERT sudah kamu temui saat [mereplikasi Vision Transformer](../pytorch-paper-replicating/index.md).
ViT justru meminjam gagasannya dari dunia teks.

| Di ViT | Di BERT |
| --- | --- |
| Gambar dipotong menjadi patch | Kalimat dipotong menjadi token |
| Patch embedding (`Conv2d`) | Token embedding (`nn.Embedding`) |
| *Class token* yang dipelajari | Token `[CLS]` |
| Position embedding | Position embedding |
| - | Segment embedding |
| 12 encoder, LayerNorm **sebelum** sublapisan | 12 encoder, LayerNorm **sesudah** sublapisan |
| Dilatih dengan gambar berlabel | Dilatih dengan teks tanpa label |

Belum membaca bab ViT? Tidak masalah. Semua bagian dijelaskan lagi dari awal dengan contoh teks.

## Notasi bentuk tensor

| Huruf | Arti | Nilai pada BERT base |
| --- | --- | --- |
| `B` | jumlah kalimat dalam satu batch | bebas |
| `L` | jumlah token per kalimat | maksimum 512 |
| `H` | ukuran vektor tiap token (*hidden size*) | 768 |
| `V` | ukuran vocabulary | 30.522 |

Contohnya, `[B, L, H]` dibaca "B kalimat, masing-masing L token, masing-masing 768 angka".

## Dua jenis kode

- **Python biasa** untuk contoh kecil. Angkanya bisa kamu cocokkan dengan hitungan tangan.
- **PyTorch** untuk membangun model sungguhan. Yang diperiksa adalah bentuk tensor dan jumlah parameternya, karena nilai
  awal bobotnya acak.

Jalankan kode PyTorch secara berurutan dalam satu notebook, karena kelas pada satu halaman dipakai lagi di halaman
berikutnya.

## Ringkasan

- IndoBERT memakai arsitektur BERT, sehingga bab ini adalah fondasinya.
- Kita akan menghitung *attention* dengan tangan, lalu membangun BERT dari nol.
- Banyak bagiannya sama dengan Vision Transformer.
