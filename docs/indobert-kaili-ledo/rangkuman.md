# Rangkuman

## Learning objectives

- Mengingat kembali alur penelitian dari awal sampai akhir.

## Alur lengkap

```mermaid
flowchart TD
    A[Kumpulkan data] --> B[Bersihkan]
    B --> C[Label dan bagi]
    C --> D[Model A]
    C --> E[Adaptasi MLM]
    E --> F[Model B]
    D --> G[Metrik dan perbandingan]
    F --> G
    G --> H[Analisis kesalahan]
    H --> I[Laporan dan demo]
```

## Daftar periksa

- [ ] Izin dan sumber data tercatat.
- [ ] Dialek dipastikan oleh penutur.
- [ ] Duplikat dihapus sebelum data dibagi.
- [ ] Kalimat validasi dan uji tidak ada di korpus.
- [ ] Kappa dilaporkan.
- [ ] Model A dan B hanya berbeda pada adaptasi.
- [ ] Beberapa *seed*, rata-rata dan simpangan baku.
- [ ] Keterbatasan penelitian ditulis.

## Ringkasan

- IndoBERT menjadi titik awal, teks Ledo menjadi bahan adaptasi.
- Perbandingan yang adil menentukan kuatnya kesimpulan.
