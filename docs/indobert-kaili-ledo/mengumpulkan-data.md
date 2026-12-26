# Mengumpulkan Data

## Learning objectives

- Membedakan korpus tanpa label dan data berlabel.
- Mengetahui sumber teks dan etika pengambilannya.
- Mencatat asal setiap teks.

## Dua jenis data

| Jenis | Isi | Dipakai untuk |
| --- | --- | --- |
| **Korpus** | teks Ledo tanpa label | adaptasi (model B) |
| **Data berlabel** | teks dan labelnya | *fine-tuning* dan evaluasi (A dan B) |

Korpus lebih mudah diperbanyak karena tidak perlu dinilai satu per satu.

## Sumber yang mungkin

- Cerita rakyat dan naskah sastra daerah.
- Kamus dan contoh kalimatnya.
- Bahan ajar muatan lokal.
- Tulisan atau transkrip dari penutur asli.
- Publikasi kebahasaan dari lembaga bahasa atau kampus.
- Unggahan publik di media sosial, dengan memperhatikan aturan platform.

## Izin dan privasi

- Minta izin pemilik naskah atau narasumber, sebaiknya tertulis.
- Hapus nama, nomor telepon, alamat, dan data pribadi lain.
- Periksa ketentuan lisensi sebelum membagikan dataset.
- Tanyakan kepada kampus apakah penelitianmu memerlukan persetujuan etik.

## Catat asal data

Buat satu berkas catatan, misalnya `sumber.csv`:

```text
id,sumber,jenis,izin,dialek_diverifikasi,tanggal
S01,...,cerita rakyat,ya,ya,...
```

Catatan ini dipakai untuk menulis bagian metodologi dan untuk menelusuri data yang bermasalah.

## Seberapa banyak?

Tidak ada angka minimum yang pasti. Hitung dan laporkan jumlah kalimat serta kata. Kamu juga bisa menguji pengaruh
ukuran korpus dengan memakai 25%, 50%, dan 100% data pada adaptasi.

```python
with open("ledo_korpus_mentah.txt", encoding="utf-8") as f:
    kalimat = [baris.strip() for baris in f if baris.strip()]

print("Jumlah kalimat:", len(kalimat))
print("Jumlah kata   :", sum(len(k.split()) for k in kalimat))
```

## Ringkasan

- Kumpulkan korpus tanpa label dan data berlabel.
- Utamakan izin, privasi, dan kepastian dialek.
- Catat sumber sejak awal.
