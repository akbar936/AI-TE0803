# AI-TE1003
# ENERGY PREDICTION

Proyek ini merupakan implementasi prediksi konsumsi energi listrik rumah tangga menggunakan dataset publik **Individual Household Electric Power Consumption** dari UCI Machine Learning Repository (ID 235).

Program mengambil dataset melalui library `ucimlrepo`, melakukan preprocessing, melatih lima algoritma, lalu mengevaluasi dan membandingkan hasil prediksi.

## 1. Tujuan Proyek

Tujuan proyek ini adalah:

1. Mengambil dataset konsumsi listrik rumah tangga dari UCI secara langsung menggunakan Python.
2. Membersihkan dan mengolah data mentah menjadi data konsumsi energi harian.
3. Membentuk fitur historis (*lag features*) untuk membantu model mempelajari pola konsumsi.
4. Menerapkan lima algoritma prediksi:
   - Decision Tree Regressor
   - Random Forest Regressor
   - Support Vector Regression (SVR)
   - ARIMA
   - Long Short-Term Memory (LSTM)
5. Mengevaluasi dan membandingkan hasil model menggunakan MAE, RMSE, dan MAPE.
6. Menyimpan grafik aktual dibandingkan prediksi dan tabel evaluasi agar dapat dianalisis lebih lanjut.

## 2. Dataset

**Nama:** Individual Household Electric Power Consumption  
**Sumber:** UCI Machine Learning Repository  
**ID UCI:** 235  
**Halaman dataset:** <https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption>

Dataset berisi pengukuran konsumsi listrik rumah tangga yang direkam setiap menit selama beberapa tahun.

Variabel utama yang digunakan pada proyek ini adalah:

| Variabel | Keterangan |
|---|---|
| `Date` | Tanggal pengukuran |
| `Time` | Waktu pengukuran |
| `Global_active_power` | Daya aktif rumah tangga dalam kW |

Variabel pengukuran lain yang tersedia pada dataset antara lain `Global_reactive_power`, `Voltage`, `Global_intensity`, dan `Sub_metering_1` sampai `Sub_metering_3`. Versi proyek ini menggunakan `Global_active_power` sebagai dasar pembentukan target energi harian.

### Pembentukan target

Nilai `Global_active_power` merupakan daya aktif dalam kW. Proyek mengestimasi energi harian dengan rumus:

`Energi harian (kWh) = rata-rata daya aktif harian (kW) × 24 jam`

Hari dengan jumlah pengukuran valid kurang dari 1000 sampel per menit tidak digunakan. Karena itu, beberapa tanggal dapat tidak muncul pada data hasil preprocessing.

**Catatan:** hasil ini merupakan estimasi energi harian dari rata-rata daya aktif, bukan penjumlahan langsung seluruh sampel satu menit. Interpretasikan hasil sesuai metode tersebut dalam laporan penelitian.

## 3. Kebutuhan Sistem dan Spesifikasi

### Perangkat keras

Tidak membutuhkan perangkat keras khusus. Komputer atau laptop yang dapat menjalankan Python sudah cukup.

Rekomendasi praktis:
- Sistem operasi: Windows 10/11, Linux, atau macOS.
- RAM: minimal 8 GB disarankan, terutama untuk menjalankan LSTM.
- Ruang penyimpanan: sediakan ruang kosong untuk dataset, library Python, cache, dan hasil eksperimen.
- Koneksi internet: diperlukan saat pertama kali mengambil dataset dari UCI.

Spesifikasi di atas merupakan rekomendasi penggunaan, bukan batas minimum resmi dari seluruh library.

### Perangkat lunak

- Python 3.10 atau versi yang kompatibel dengan versi library yang dipasang.
- Visual Studio Code atau editor Python lainnya.
- Terminal/PowerShell.
- Koneksi internet untuk pengambilan dataset pertama kali.

### Library Python

| Library | Kegunaan |
|---|---|
| `ucimlrepo` | Mengambil dataset dari UCI |
| `pandas` | Mengolah tabel dan data deret waktu |
| `numpy` | Operasi numerik |
| `matplotlib` | Membuat grafik |
| `scikit-learn` | Decision Tree, Random Forest, SVR, scaler, dan metrik |
| `statsmodels` | Model ARIMA |
| `tensorflow` | Model LSTM |

## 4. Struktur Folder

```text
energy_prediction_project/
│
├── dataset.py
├── decision_tree.py
├── random_forest.py
├── svr.py
├── arima.py
├── lstm.py
├── evaluation.py
├── main.py
├── requirements.txt
├── README.md
│
├── data/
│   └── daily_energy.csv
│
└── results/
    ├── decision_tree.png
    ├── random_forest.png
    ├── svr.png
    ├── arima.png
    ├── lstm.png
    ├── comparison_metrics.csv
    └── *_predictions.csv
```

Keterangan file:

| File | Fungsi |
|---|---|
| `dataset.py` | Mengambil dataset UCI, membersihkan data, membentuk energi harian, membuat fitur, dan membagi dataset |
| `decision_tree.py` | Implementasi Decision Tree Regressor |
| `random_forest.py` | Implementasi Random Forest Regressor |
| `svr.py` | Implementasi Support Vector Regression |
| `arima.py` | Implementasi ARIMA |
| `lstm.py` | Implementasi LSTM |
| `evaluation.py` | Menghitung metrik evaluasi dan menyimpan hasil prediksi |
| `main.py` | Menjalankan kelima algoritma, membuat grafik terpisah, dan menyusun tabel perbandingan |
| `requirements.txt` | Daftar library yang dibutuhkan |
| `data/` | Menyimpan cache data energi harian |
| `results/` | Menyimpan grafik, prediksi, dan hasil evaluasi |

## 5. Instalasi dan Persiapan

Buka terminal pada folder proyek.

### 5.1 Membuat virtual environment

Windows PowerShell:

```powershell
python -m venv env
```

Aktifkan environment:

```powershell
.\env\Scripts\Activate.ps1
```

Jika PowerShell memblokir aktivasi, gunakan Command Prompt:

```cmd
env\Scripts\activate.bat
```

### 5.2 Memasang library

Pastikan virtual environment sudah aktif, kemudian jalankan:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Jika file `requirements.txt` belum tersedia atau ingin memasang secara langsung:

```bash
python -m pip install ucimlrepo pandas numpy matplotlib scikit-learn statsmodels tensorflow
```

### 5.3 Memilih interpreter di VS Code

1. Tekan `Ctrl + Shift + P`.
2. Pilih `Python: Select Interpreter`.
3. Pilih interpreter dari folder `env`.
4. Buka terminal baru dan pastikan environment aktif.

## 6. Cara Menjalankan Program

Jalankan perintah dari folder utama proyek.

### 6.1 Menguji pengambilan dan preprocessing dataset

```bash
python dataset.py
```

Program akan mengambil dataset UCI pada penggunaan pertama, memprosesnya, lalu menyimpan cache ke:

```text
data/daily_energy.csv
```

Pada proses berikutnya, file cache digunakan agar dataset tidak perlu diambil ulang setiap kali program dijalankan.

Untuk mengambil ulang dataset, hapus `data/daily_energy.csv`, kemudian jalankan kembali `python dataset.py`.

### 6.2 Menjalankan satu algoritma

Contoh menjalankan Random Forest:

```bash
python random_forest.py
```

Contoh lainnya:

```bash
python decision_tree.py
python svr.py
python arima.py
python lstm.py
```

### 6.3 Menjalankan seluruh algoritma

```bash
python main.py
```

`main.py` menjalankan kelima algoritma secara berurutan. Setiap model melakukan training, menghasilkan prediksi, menghitung metrik, dan membuat grafik tersendiri.

## 7. Tahapan Pengolahan Data

Alur program secara umum:

1. **Pengambilan dataset:** `dataset.py` mengambil dataset UCI ID 235 menggunakan `fetch_ucirepo`.
2. **Data cleaning:** mengubah nilai daya menjadi numerik, mengolah tanggal dan waktu, serta menangani nilai yang tidak valid.
3. **Agregasi harian:** menghitung rata-rata daya aktif harian dan mengalikannya dengan 24 untuk memperoleh estimasi kWh/hari.
4. **Feature engineering:** membentuk fitur lag 1, 2, 3, 7, 14, dan 30 pengamatan valid sebelumnya, serta fitur hari dalam minggu dan bulan.
5. **Pembagian dataset:** data dibagi secara kronologis menjadi 70% training, 15% validation, dan 15% testing.
6. **Training model:** lima algoritma dilatih menggunakan data training dan validation sesuai implementasi masing-masing.
7. **Prediksi:** model menghasilkan estimasi energi pada bagian testing.
8. **Evaluasi:** hasil prediksi dibandingkan dengan nilai aktual menggunakan MAE, RMSE, dan MAPE.

Validation digunakan sebagai bagian data untuk membantu pemilihan model atau parameter. Pada kode proyek ini, model Decision Tree, Random Forest, SVR, dan ARIMA final menggunakan gabungan training dan validation. LSTM menggunakan validation internal dari bagian data training gabungan.

## 8. Algoritma yang Digunakan

### 8.1 Decision Tree Regressor

Membentuk aturan keputusan berdasarkan fitur historis untuk memperkirakan energi harian.

### 8.2 Random Forest Regressor

Menggabungkan banyak pohon keputusan untuk menghasilkan prediksi regresi.

### 8.3 Support Vector Regression (SVR)

Menggunakan pendekatan Support Vector untuk membentuk fungsi regresi. Fitur dan target dinormalisasi menggunakan `StandardScaler` yang dipasang pada data training.

### 8.4 ARIMA

Menggunakan pola deret waktu historis untuk memprediksi nilai berikutnya. Implementasi proyek memakai konfigurasi ARIMA `(2, 1, 2)` dan pembaruan histori satu langkah ke depan.

### 8.5 LSTM

Menggunakan jaringan saraf berulang untuk mempelajari urutan data. Implementasi menggunakan 14 pengamatan sebelumnya sebagai satu sequence untuk memprediksi pengamatan berikutnya.

## 9. Evaluasi Model

Tiga metrik yang digunakan:

### MAE — Mean Absolute Error

Mengukur rata-rata nilai absolut selisih antara aktual dan prediksi. Semakin kecil MAE, semakin kecil rata-rata kesalahannya.

### RMSE — Root Mean Squared Error

Mengukur akar rata-rata kuadrat kesalahan. Metrik ini memberi penalti lebih besar pada kesalahan yang besar.

### MAPE — Mean Absolute Percentage Error

Mengukur rata-rata kesalahan absolut dalam persentase. Pada implementasi proyek, nilai aktual nol dikecualikan dari perhitungan MAPE.

Secara umum, nilai MAE, RMSE, dan MAPE yang lebih kecil menunjukkan kesalahan prediksi yang lebih rendah. Pemilihan model terbaik sebaiknya mempertimbangkan ketiga metrik serta tujuan penggunaan.

## 10. Hasil Program

Setelah `python main.py` selesai, folder `results/` berisi:

| File | Isi |
|---|---|
| `decision_tree.png` | Grafik aktual dan prediksi Decision Tree |
| `random_forest.png` | Grafik aktual dan prediksi Random Forest |
| `svr.png` | Grafik aktual dan prediksi SVR |
| `arima.png` | Grafik aktual dan prediksi ARIMA |
| `lstm.png` | Grafik aktual dan prediksi LSTM |
| `comparison_metrics.csv` | Tabel MAE, RMSE, dan MAPE semua model |
| `decision_tree_predictions.csv` | Data aktual dan prediksi Decision Tree |
| `random_forest_predictions.csv` | Data aktual dan prediksi Random Forest |
| `svr_predictions.csv` | Data aktual dan prediksi SVR |
| `arima_predictions.csv` | Data aktual dan prediksi ARIMA |
| `lstm_predictions.csv` | Data aktual dan prediksi LSTM |

## 11. Catatan dan Batasan Metodologi

- Dataset berasal dari satu rumah tangga di Prancis sehingga pola konsumsi belum tentu mewakili rumah tangga di Indonesia.
- Target yang digunakan adalah estimasi energi harian, bukan prediksi daya sesaat.
- Karena hari dengan sampel kurang dari 1000 dibuang, fitur lag menunjukkan pengamatan valid sebelumnya dan tidak selalu berarti tepat satu hari kalender sebelumnya.
- Model fitur lag dan LSTM dievaluasi dengan pendekatan *rolling one-step-ahead*: nilai aktual sebelumnya tersedia untuk membentuk prediksi berikutnya.
- ARIMA juga diperbarui menggunakan nilai aktual setelah setiap prediksi.
- Oleh karena itu, hasil evaluasi menggambarkan skenario prediksi satu langkah dengan histori aktual yang terus diperbarui, bukan prediksi seluruh periode test sekaligus tanpa pembaruan.
- Parameter model pada proyek ini merupakan konfigurasi awal dan belum tentu optimal.
- Perbandingan yang adil perlu menggunakan periode test dan skema evaluasi yang sama untuk semua model.
- Hasil metrik harus diperoleh dari eksekusi program; jangan mengisi nilai hasil penelitian berdasarkan perkiraan.

## 12. Troubleshooting

### Import library tidak ditemukan

Contoh:

```text
Import "numpy" could not be resolved
```

Pasang library pada environment aktif:

```bash
python -m pip install numpy
```

Pastikan VS Code menggunakan interpreter dari folder `env`.

### Dataset gagal diambil

Periksa koneksi internet, instalasi `ucimlrepo`, dan akses ke halaman UCI.

```bash
python -m pip install --upgrade ucimlrepo
```

### Grafik tidak muncul

Pastikan Matplotlib terinstal:

```bash
python -m pip install --upgrade matplotlib
```

### Menghapus cache dataset

Jika ingin membangun ulang data hasil preprocessing, hapus:

```text
data/daily_energy.csv
```

Kemudian jalankan:

```bash
python dataset.py
```

---

# Referensi

https://jurnal.stkippgritulungagung.ac.id/index.php/jipi/article/view/9189

https://journal-isi.org/index.php/isi/article/view/959/480

https://journal.undiknas.ac.id/index.php/tiers/article/view/2475/690

https://jurnal.uniraya.ac.id/index.php/JI/article/view/360/299

https://electrician.unila.ac.id/index.php/ojs/article/view/2143/365


**Catatan penggunaan:** proyek ini merupakan implementasi eksperimen Machine Learning untuk simulasi dan evaluasi prediksi konsumsi energi listrik. Hasilnya belum otomatis menjadi model yang berjalan pada ESP32. Integrasi ke Energy Meter ESP32 memerlukan tahap lanjutan, seperti pemilihan model, ekspor model atau parameter, dan penyesuaian kemampuan komputasi perangkat.
"""
