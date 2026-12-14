# AI Chess Prediction

Prediksi hasil pertandingan catur daring (white menang, black menang, atau draw) hanya dari fitur pra-pertandingan dan fase pembukaan, menggunakan machine learning pada dataset platform Lichess.

Proyek ini adalah tugas Kecerdasan Artifisial, S1 Sains Data, Fakultas Matematika dan Ilmu Pengetahuan Alam, Universitas Negeri Surabaya, kelas 2025 INT.

## Tim

| Peran | Nama | NIM |
| --- | --- | --- |
| Ketua | Muhammad Zaki | 25031554091 |
| Anggota 1 | Hammam Arifyanto | 25031554112 |
| Anggota 2 | Muhammad Rafi Pratama | 25031554035 |

## Dataset

Dataset yang digunakan adalah [Chess Game Dataset](https://www.kaggle.com/datasets/datasnaek/chess) dari Kaggle, berisi 20.058 pertandingan Lichess dengan 16 atribut. Notebook mengunduh dataset secara otomatis memakai `kagglehub`, tanpa upload manual dan tanpa autentikasi:

```python
import kagglehub

path = kagglehub.dataset_download("datasnaek/chess")
df = pd.read_csv(f"{path}/games.csv")
```

Setelah 945 baris duplikat dihapus dan delapan atribut dibuang (pengenal: `id`, `white_id`, `black_id`; penanda waktu: `created_at`, `last_move_at`; serta atribut pasca-pertandingan penyebab data leakage: `turns`, `victory_status`, `moves`), diperoleh 19.113 pertandingan bersih tanpa nilai kosong.

Distribusi target sangat tidak seimbang: white 49,94%, black 45,41%, draw hanya 4,65% (rasio white : draw = 10,75 : 1). Karena itu metrik evaluasi yang dipakai adalah Macro F1, Balanced Accuracy, dan Recall kelas draw, bukan akurasi biasa.

## Cara Menjalankan

Notebook utama dapat dijalankan langsung di Google Colab dari awal sampai akhir. Dataset terunduh otomatis dari Kaggle, jadi tidak ada berkas yang perlu diupload manual.

Pustaka yang digunakan: Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, dan kagglehub.

## Struktur Notebook

- **Requirements**: impor pustaka.
- **EDA**: pengunduhan dan pembersihan data, distribusi target, statistik dan outlier fitur numerik.
- **Feature Engineering**: pembentukan fitur turunan rating, kontrol waktu, dan pembukaan.
- **Preprocessing & Evaluasi**: pembagian data, Pipeline preprocessing, dan fungsi metrik.
- **Modeling & Hyperparameter Tuning**: pelatihan baseline, penyetelan hyperparameter, dan diagnosis overfitting melalui perbandingan skor latih dan uji.
- **Evaluasi Data Uji**: perbandingan metrik semua model, classification report, confusion matrix, permutation importance, dan koefisien Logistic Regression.

