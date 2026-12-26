# Belajar PyTorch

Catatan dan materi belajar PyTorch dalam bahasa Indonesia, dari tensor sampai deployment model.
Dibangun dengan [MkDocs](https://www.mkdocs.org/) dan [Material for MkDocs](https://squidfunk.github.io/mkdocs-material/).

**Baca di sini:** <https://TopekoX.github.io/materi-pytorch/>

## Isi materi

| Bab | Yang dibahas |
| --- | --- |
| [PyTorch Fundamental](docs/pytorch-fundamental/index.md) | Pengantar machine learning, tensor, operasi tensor, dan GPU |
| [PyTorch Workflow](docs/pytorch-workflow/index.md) | Membangun, melatih, menyimpan, dan memuat model |
| [Neural Network Classification](docs/pytorch-classification/index.md) | Klasifikasi biner dan multiclass, non-linearitas, metrik |
| [Computer Vision](docs/pytorch-computer-vision/index.md) | FashionMNIST, `DataLoader`, CNN TinyVGG, confusion matrix |
| [Custom Datasets](docs/pytorch-custom-datasets/index.md) | `ImageFolder`, `Dataset` buatan sendiri, augmentasi |
| [Going Modular](docs/pytorch-going-modular/index.md) | Memecah notebook menjadi skrip Python |
| [Transfer Learning](docs/pytorch-transfer-learning/index.md) | EfficientNet pre-trained dan feature extraction |
| [Experiment Tracking](docs/pytorch-experiment-tracking/index.md) | TensorBoard dan perbandingan eksperimen |
| [Paper Replicating](docs/pytorch-paper-replicating/index.md) | Membangun Vision Transformer (ViT) dari paper |
| [Model Deployment](docs/pytorch-model-deployment/index.md) | Gradio dan Hugging Face Spaces |
| [PyTorch 2.0 dan torch.compile](docs/pytorch-2/index.md) | Fitur PyTorch 2.0 dan eksperimen kecepatan |
| [Extra: IndoBERT](docs/indobert/index.md) | Dasar NLP, konsep BERT, Hugging Face, dan fine-tuning |
| [Extra: IndoBERT untuk Kaili Ledo](docs/indobert-kaili-ledo/index.md) | Adaptasi IndoBERT, analisis sentimen, dan evaluasi |

Pengetahuan dan perangkat yang perlu disiapkan ada di halaman [Prasyarat](docs/getting-started/index.md).

## Menjalankan secara lokal

Perintah berikut hanya untuk membangun situs. PyTorch tidak diperlukan.

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
mkdocs serve
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdocs serve
```

Pratinjau tersedia di <http://127.0.0.1:8000> dan diperbarui otomatis saat file diubah.

Saat build, Material menampilkan pengumuman tentang akhir masa dukungannya. Itu pemberitahuan dari pembuatnya,
bukan kesalahan di proyek ini, dan tidak menggagalkan `--strict`.

## Struktur proyek

```text
mkdocs.yml            identitas situs, tema, navigasi, dan ekstensi
requirements.txt      dependency untuk membangun situs
docs/
  index.md            halaman depan
  getting-started/    prasyarat
  pytorch-*/          satu folder per bab, satu file per sub-bab
  indobert/           bab tambahan IndoBERT
  indobert-kaili-ledo/  bab penelitian IndoBERT
  assets/images/      ilustrasi
  assets/vendor/      Mermaid yang disertakan di repo
  javascripts/        konfigurasi MathJax dan Mermaid
  stylesheets/        CSS tambahan
```

## Menulis materi

Halaman baru memerlukan dua hal: file di `docs/<bab>/` dan satu baris di `nav` pada `mkdocs.yml`.

- Gunakan bahasa Indonesia dan judul yang pendek. Label di `nav` sama dengan judul H1 halaman.
- Susunan halaman: tujuan belajar, isi, latihan (jika ada), ringkasan.
- Tulis output kode dalam blok ```` ```text title="Output" ````, dan hanya jika hasilnya pasti.
- Ilustrasi memakai latar putih, tanpa teks yang tumpang tindih.

Rumus ditulis dengan `$...$` atau `$$...$$` (MathJax). Diagram memakai blok ```` ```mermaid ````.

Sebelum membuat pull request, pastikan build lolos:

```bash
mkdocs build --strict
```

Perubahan masuk ke `main` lewat branch dan pull request.

## Deploy

```bash
mkdocs gh-deploy --force
```

Perintah ini membangun situs lalu mendorongnya ke branch `gh-pages`, yang disajikan oleh GitHub Pages.

## Ketergantungan jaringan

- **MathJax** 3.2.2 dimuat dari `cdn.jsdelivr.net`, sehingga rumus memerlukan koneksi internet.
- **Mermaid** sudah disertakan di `docs/assets/vendor/mermaid/` (versinya tercatat di `VERSION.txt`).

## Lisensi

[MIT License](LICENSE). Library Mermaid yang disertakan memiliki
[lisensi MIT sendiri](docs/assets/vendor/mermaid/LICENSE).
