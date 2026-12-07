# Energy Prediction - UCI Household Power Consumption

Proyek ini mengambil dataset UCI ID 235 menggunakan `ucimlrepo`,
mengubah pengukuran daya aktif menjadi estimasi energi harian,
membuat fitur lag, lalu membandingkan lima algoritma regresi/time-series.

## Struktur

- `dataset.py`: unduh, bersihkan, dan siapkan dataset.
- `decision_tree.py`: model Decision Tree.
- `random_forest.py`: model Random Forest.
- `svr.py`: model Support Vector Regression.
- `arima.py`: model ARIMA.
- `lstm.py`: model LSTM.
- `evaluation.py`: metrik dan penyimpanan prediksi.
- `main.py`: jalankan semua model dan bandingkan.
- `data/`: cache data harian.
- `results/`: hasil prediksi, metrik, dan grafik.

## Instalasi

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Jika PowerShell memblokir aktivasi, jalankan Python dari environment secara langsung
atau gunakan Command Prompt dan perintah:

```cmd
.venv\Scripts\activate.bat
```

Install:

```bash
python -m pip install -r requirements.txt
```

## Jalankan

Uji pengambilan dan preprocessing:

```bash
python dataset.py
```

Jalankan satu algoritma:

```bash
python random_forest.py
```

Jalankan semua algoritma:

```bash
python main.py
```

Pertama kali dijalankan, `ucimlrepo` akan mengunduh dataset dari UCI.
Hasil olahan harian disimpan sebagai cache di `data/daily_energy.csv`.
Untuk mengunduh ulang dan membangun cache, hapus file cache tersebut.

## Catatan metodologi

- Target adalah estimasi energi harian (kWh/hari), dihitung sebagai
  rata-rata `Global_active_power` (kW) selama satu hari dikalikan 24 jam.
- Hanya hari dengan minimal 1000 sampel pengukuran per menit yang digunakan.
- Pembagian data kronologis: 70% train, 15% validation, 15% test.
- Model final Decision Tree, Random Forest, SVR, dan ARIMA dilatih pada
  gabungan train + validation. LSTM menggunakan validation_split internal
  pada bagian training final.
- Model berbasis fitur lag dan LSTM diuji dengan pendekatan rolling
  one-step-ahead: nilai aktual sebelumnya tersedia sebagai histori.
- ARIMA juga menggunakan rolling one-step-ahead dengan memperbarui histori
  menggunakan nilai aktual setelah setiap prediksi.
- MAPE dapat bermasalah jika nilai aktual nol; kode mengecualikan nilai nol.
- Hasil metrik belum dijamin bagus; parameter model perlu dituning dan
  metodologi evaluasi harus dijelaskan di laporan.

Dataset:
https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption
