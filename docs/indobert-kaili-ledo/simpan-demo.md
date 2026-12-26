# Simpan dan Demo

## Learning objectives

- Memuat model yang sudah disimpan.
- Membuat demo sederhana dengan Gradio (opsional).

## Memuat model

`latih.py` sudah menyimpan model dan tokenizer.

```python
from transformers import pipeline

klasifikasi = pipeline("text-classification", model="model/model-b-1")
print(klasifikasi("<kalimat Kaili Ledo>", top_k=None))
```

## Demo Gradio

```bash
pip install gradio
```

```python
import gradio as gr

def prediksi(teks):
    hasil = klasifikasi(teks, top_k=None)
    return {h["label"]: h["score"] for h in hasil}

gr.Interface(fn=prediksi,
             inputs=gr.Textbox(label="Kalimat Kaili Ledo"),
             outputs=gr.Label(label="Sentimen")).launch()
```

Dasar Gradio dibahas di [bab Model Deployment](../pytorch-model-deployment/index.md).

## Sebelum dibagikan

- Pastikan izin data memperbolehkan model dibagikan.
- Tulis **model card**: model dasar, sumber data, ukuran, metrik, dan keterbatasan.
- Jelaskan bahwa model bisa salah dan tidak boleh menjadi satu-satunya dasar keputusan.

## Ringkasan

- Simpan model bersama tokenizernya.
- Sertakan keterbatasan saat membagikan.
