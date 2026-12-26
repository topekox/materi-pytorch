# Bahasa Kaili Ledo

## Learning objectives

- Mengenal bahasa Kaili Ledo secara singkat.
- Memahami arti bahasa berdaya rendah (*low-resource*).
- Mengetahui dampaknya pada pembuatan model.

## Latar singkat

**Kaili** adalah kelompok ragam bahasa rumpun Austronesia yang dituturkan masyarakat Kaili di Sulawesi Tengah, termasuk
di sekitar Palu. **Ledo** adalah salah satu ragamnya, dengan kode ISO 639-3 `lew`.

!!! note "Lengkapi dari sumber bahasa"
    Jumlah penutur, wilayah sebaran, ejaan, dan tata bahasa sebaiknya diambil dari publikasi kebahasaan yang bisa
    disitasi serta dikonfirmasi kepada penutur asli. Halaman ini sengaja tidak memuat angka atau contoh kalimat Ledo
    yang belum diverifikasi.

## Bahasa berdaya rendah

Sebuah bahasa disebut **berdaya rendah** jika data digital dan alat NLP-nya sedikit. Akibatnya:

| Kendala | Dampak |
| --- | --- |
| Teks digital sedikit | Model sulit belajar pola bahasa |
| Data berlabel hampir tidak ada | Harus membuat label sendiri |
| Ejaan bisa beragam | Kata yang sama terlihat berbeda bagi model |
| Bercampur dengan bahasa Indonesia | Perlu aturan teks mana yang diterima |

## Mengapa berangkat dari IndoBERT?

Melatih BERT dari nol memerlukan korpus yang sangat besar. **IndoBERT** sudah mempelajari bahasa Indonesia, dan kita
menduga sebagian pengetahuannya berguna untuk Ledo: keduanya ditulis dengan alfabet Latin, dan penuturnya hidup
berdampingan dengan bahasa Indonesia.

Ini masih **dugaan**, bukan fakta. Penelitianmu bertugas mengujinya.

## Latihan

1. Sebutkan tiga sumber teks Ledo yang mungkin bisa kamu akses.
2. Tanyakan kepada penutur asli: adakah ejaan yang biasa ditulis dengan lebih dari satu cara?

## Ringkasan

- Kaili Ledo (`lew`) dituturkan di Sulawesi Tengah.
- Data yang sedikit adalah tantangan utama.
- IndoBERT dipakai sebagai titik awal, dan manfaatnya harus dibuktikan lewat percobaan.
