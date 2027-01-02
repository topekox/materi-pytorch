# Batasan BERT

## Learning objectives

- Mengetahui kelemahan utama BERT.
- Memilih jalan keluar untuk tiap kelemahan.
- Menentukan kapan BERT bukan pilihan yang tepat.

## 1. Panjang teks terbatas

Batasnya 512 token karena tabel posisinya hanya sepanjang itu. Untuk teks yang lebih panjang:

| Cara | Cocok untuk |
| --- | --- |
| Ambil bagian awal | berita, yang intinya di depan |
| Ambil awal dan akhir | ulasan, yang kesimpulannya sering di belakang |
| Potong menjadi jendela, lalu gabungkan skornya | dokumen panjang, tanya jawab |
| Model khusus teks panjang, misalnya Longformer | jika sumber daya memungkinkan |

```python
def awal_dan_akhir(ids, maks=510, awal=128):
    """Sisakan 2 tempat untuk [CLS] dan [SEP]."""
    if len(ids) <= maks:
        return ids
    return ids[:awal] + ids[-(maks - awal):]

hasil = awal_dan_akhir(list(range(1000)))
print(len(hasil), hasil[:2], hasil[127:129], hasil[-1])
```

```text title="Output"
510 [0, 1] [127, 618] 999
```

Token 0 sampai 127 dipertahankan, lalu melompat ke 618 sampai akhir.

## 2. Tidak untuk menulis teks

BERT dilatih mengisi kekosongan dengan melihat kedua sisi. Saat menulis, sisi kanannya belum ada. Untuk meringkas, menerjemahkan,
atau bercakap-cakap, pakai model dengan decoder.

## 3. Biaya komputasi

*Attention* tumbuh kuadratik terhadap panjang teks, dan BERT base memiliki sekitar 110 juta parameter. Di CPU, satu kalimat masih
wajar, tetapi jutaan kalimat akan lama. Pilihannya: memperpendek teks, memakai model distilasi, atau memakai model sederhana
jika hasilnya sudah cukup.

## 4. Pengetahuannya berhenti

BERT hanya mengetahui teks yang ada saat pre-training. Kata dan peristiwa baru tidak dikenalnya. Ia juga tidak bisa menunjukkan
sumber dari yang "diketahuinya", sehingga tebakan `[MASK]` bukan rujukan fakta.

## 5. Bias dari data

Model meniru pola di data latih, termasuk prasangka. Contohnya ada di [Mengisi Kata Kosong](mengisi-kata.md). *Fine-tuning* tidak
menghapusnya secara otomatis.

## 6. Sulit dijelaskan

Kita bisa menggambar bobot *attention*, tetapi gambar itu belum tentu menunjukkan alasan di balik keputusan. Dengan 12 lapisan ×
12 head, ada 144 matriks bobot untuk satu kalimat, dan informasinya masih bercampur lewat residual dan *feed-forward*.

Cara yang lebih dapat dipercaya adalah menguji **perilakunya**: ubah satu kata, lalu lihat apakah hasilnya berubah sebagaimana
mestinya.

## 7. Terikat pada bahasa dan bidangnya

`bert-base-uncased` belajar dari buku dan Wikipedia bahasa Inggris. Pada teks Indonesia, teks medis, atau percakapan penuh singkatan,
kemampuannya turun. Gejala awalnya terlihat dari tokenisasi: kata-kata penting pecah menjadi banyak kepingan.

## Kapan tidak memakai BERT?

```mermaid
flowchart TD
    A{"Perlu menulis<br/>teks baru?"} -->|ya| B["Model dengan decoder"]
    A -->|tidak| C{"Aturan atau kata kunci<br/>sudah cukup?"}
    C -->|ya| D["Pakai aturan"]
    C -->|tidak| E{"TF-IDF + model linear<br/>sudah memenuhi target?"}
    E -->|ya| F["Pakai itu:<br/>cepat dan mudah dijelaskan"]
    E -->|tidak| G["BERT atau turunannya"]
```

Selalu buat *baseline* sederhana lebih dulu. Jika BERT hanya unggul sedikit, tanyakan apakah selisih itu sepadan dengan biayanya.
Cara membuatnya ada di [Baseline](../indobert-kaili-ledo/baseline.md).

## Latihan

Sebuah toko ingin menjawab pertanyaan pelanggan secara otomatis dengan kalimat yang ramah. Cocokkah BERT?

??? success "Jawaban"
    Tidak untuk menulis jawabannya. Namun BERT bisa dipakai untuk mengenali **jenis** pertanyaannya, misalnya pengiriman atau
    pengembalian barang, lalu sistem memilih jawaban yang sudah disiapkan.

## Ringkasan

- BERT terbatas pada 512 token dan tidak dirancang untuk menulis.
- Pengetahuan, bias, dan bahasanya berasal dari data pre-training.
- Mulailah dari *baseline* sederhana, lalu pakai BERT jika memang diperlukan.
