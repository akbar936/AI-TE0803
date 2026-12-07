# ANALISIS PERBANDINGAN ALGORITMA MACHINE LEARNING UNTUK PREDIKSI KONSUMSI ENERGI LISTRIK RUMAH TANGGA SEBAGAI PENGEMBANGAN SISTEM SMART ENERGY METER BERBASIS ESP32

## 1. Latar Belakang

Energi listrik merupakan salah satu kebutuhan utama dalam kehidupan sehari-hari. Penggunaan berbagai peralatan elektronik rumah tangga menyebabkan konsumsi energi listrik mengalami perubahan dari waktu ke waktu. Oleh karena itu, diperlukan sistem yang dapat memantau dan memperkirakan konsumsi energi listrik agar pengguna dapat mengetahui pola penggunaan energi serta melakukan pengelolaan konsumsi listrik secara lebih efektif.

Perkembangan teknologi Internet of Things (IoT) memungkinkan pengukuran dan pemantauan energi listrik dilakukan secara otomatis. Salah satu perangkat yang dapat digunakan adalah ESP32 sebagai mikrokontroler dan PZEM-004T sebagai modul pengukuran parameter listrik. PZEM-004T dapat mengukur tegangan, arus, daya aktif, energi listrik, frekuensi, dan faktor daya. Data hasil pengukuran kemudian dapat dibaca oleh ESP32 dan dikirimkan melalui jaringan Wi-Fi untuk disimpan dan diolah lebih lanjut.

Selain pemantauan, data historis konsumsi energi listrik juga dapat dimanfaatkan untuk melakukan prediksi menggunakan algoritma Machine Learning. Prediksi konsumsi energi dapat membantu memperkirakan kebutuhan energi pada periode berikutnya dan memberikan informasi tambahan dalam pengelolaan penggunaan listrik rumah tangga.

Penelitian ini berfokus pada analisis perbandingan lima algoritma Machine Learning, yaitu Decision Tree Regressor, Random Forest Regressor, Support Vector Regression (SVR), Autoregressive Integrated Moving Average (ARIMA), dan Long Short-Term Memory (LSTM). Pengujian dilakukan menggunakan dataset publik *Individual Household Electric Power Consumption* dari UCI Machine Learning Repository.

Data tersebut diolah melalui tahapan preprocessing untuk menghasilkan estimasi konsumsi energi harian. Selanjutnya, setiap algoritma dilatih dan diuji menggunakan pembagian data berdasarkan urutan waktu. Hasil prediksi dievaluasi menggunakan Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), dan Mean Absolute Percentage Error (MAPE).

Melalui penelitian ini, diharapkan dapat diketahui algoritma yang memberikan performa terbaik dalam memprediksi konsumsi energi listrik berdasarkan data pengujian. Hasil penelitian juga dapat menjadi dasar pengembangan sistem Smart Energy Meter berbasis ESP32 yang tidak hanya melakukan pengukuran dan pemantauan energi listrik, tetapi juga memiliki kemampuan prediksi konsumsi energi.

## 2. Rumusan Masalah

1. Bagaimana mengolah data historis konsumsi energi listrik rumah tangga menjadi data yang dapat digunakan untuk proses prediksi?
2. Bagaimana menerapkan algoritma Decision Tree, Random Forest, SVR, ARIMA, dan LSTM untuk memprediksi konsumsi energi listrik?
3. Bagaimana perbandingan performa kelima algoritma berdasarkan nilai MAE, RMSE, dan MAPE?
4. Algoritma manakah yang menghasilkan kesalahan prediksi paling rendah berdasarkan data pengujian?

## 3. Tujuan Penelitian

1. Mengolah dataset konsumsi energi listrik rumah tangga untuk kebutuhan pemodelan Machine Learning.
2. Mengimplementasikan lima algoritma untuk melakukan prediksi konsumsi energi listrik.
3. Membandingkan performa setiap algoritma menggunakan MAE, RMSE, dan MAPE.
4. Menentukan algoritma dengan performa terbaik berdasarkan hasil evaluasi.
5. Menjadikan hasil penelitian sebagai dasar pengembangan Smart Energy Meter berbasis ESP32.

## 4. Perangkat Keras yang Direncanakan

| No. | Komponen | Fungsi |
|---|---|---|
| 1 | ESP32 | Mikrokontroler untuk membaca dan mengirim data pengukuran |
| 2 | PZEM-004T V3.0 | Mengukur tegangan, arus, daya aktif, dan energi listrik |
| 3 | Catu daya DC | Menyuplai kebutuhan daya perangkat |
| 4 | Komputer atau laptop | Menyimpan data dan menjalankan program Machine Learning |

## 5. Perangkat Lunak

| Perangkat lunak / Library | Fungsi |
|---|---|
| Python | Bahasa pemrograman utama |
| Pandas | Pengolahan dataset |
| NumPy | Operasi numerik |
| Matplotlib | Visualisasi grafik |
| Scikit-learn | Decision Tree, Random Forest, SVR, dan evaluasi |
| Statsmodels | Implementasi ARIMA |
| TensorFlow | Implementasi LSTM |
| UCI Machine Learning Repository | Sumber dataset penelitian |

## 6. Dataset Penelitian

**Nama dataset:** Individual Household Electric Power Consumption

**Sumber:** UCI Machine Learning Repository

**ID dataset:** 235

**Link:** https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

Dataset memiliki pengukuran konsumsi listrik rumah tangga dengan interval satu menit selama beberapa tahun.

Variabel utama yang digunakan:

| Variabel | Keterangan |
|---|---|
| Date | Tanggal pengukuran |
| Time | Waktu pengukuran |
| Global_active_power | Daya aktif rumah tangga dalam kW |

Target penelitian adalah estimasi konsumsi energi harian dalam kWh/hari yang dibentuk dari rata-rata daya aktif harian dikalikan 24 jam.

## 7. Algoritma yang Digunakan

1. **Decision Tree Regressor** — Membentuk aturan keputusan berdasarkan fitur historis untuk menghasilkan prediksi.
2. **Random Forest Regressor** — Menggabungkan sejumlah pohon keputusan untuk menghasilkan prediksi regresi.
3. **Support Vector Regression (SVR)** — Menggunakan pendekatan Support Vector Machine untuk membentuk fungsi regresi.
4. **ARIMA** — Memodelkan pola historis pada data deret waktu untuk memperkirakan nilai berikutnya.
5. **Long Short-Term Memory (LSTM)** — Menggunakan jaringan saraf berulang untuk mempelajari pola urutan data historis.

## 8. Metode Evaluasi

| Metrik | Fungsi | Kriteria |
|---|---|---|
| MAE | Mengukur rata-rata kesalahan absolut | Semakin kecil semakin baik |
| RMSE | Memberikan penalti lebih besar terhadap kesalahan besar | Semakin kecil semakin baik |
| MAPE | Mengukur kesalahan prediksi dalam persentase | Semakin kecil semakin baik |

## 9. Evaluasi Model

Evaluasi model dilakukan untuk mengetahui tingkat kesalahan hasil prediksi dibandingkan dengan nilai aktual. Pada penelitian ini digunakan tiga metrik evaluasi, yaitu Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), dan Mean Absolute Percentage Error (MAPE).

### 8.1 Mean Absolute Error (MAE)

MAE merupakan metrik yang digunakan untuk menghitung rata-rata nilai absolut dari selisih antara hasil prediksi dan nilai aktual.

**Rumus:**

$$
MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
$$

**Keterangan:**
- $n$ = Jumlah data pengujian.
- $y_i$ = Nilai aktual.
- $\hat{y}_i$ = Nilai hasil prediksi.
- $|y_i-\hat{y}_i|$ = Selisih absolut antara nilai aktual dan prediksi.

**Interpretasi:** Semakin kecil nilai MAE, semakin kecil rata-rata kesalahan prediksi model.

### 8.2 Root Mean Squared Error (RMSE)

RMSE merupakan metrik yang digunakan untuk menghitung akar dari rata-rata kuadrat selisih antara nilai aktual dan hasil prediksi. Metrik ini memberikan penalti lebih besar terhadap kesalahan prediksi yang besar.

**Rumus:**

$$
RMSE = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
$$

**Keterangan:**
- $n$ = Jumlah data pengujian.
- $y_i$ = Nilai aktual.
- $\hat{y}_i$ = Nilai hasil prediksi.
- $(y_i-\hat{y}_i)^2$ = Kuadrat selisih antara nilai aktual dan prediksi.

**Interpretasi:** Semakin kecil nilai RMSE, semakin kecil kesalahan prediksi. Nilai RMSE yang besar menunjukkan adanya kesalahan prediksi yang relatif besar.

### 8.3 Mean Absolute Percentage Error (MAPE)

MAPE merupakan metrik yang digunakan untuk menghitung rata-rata kesalahan absolut hasil prediksi dalam bentuk persentase terhadap nilai aktual.

**Rumus:**

$$
MAPE = \frac{100\%}{n}\sum_{i=1}^{n}
\left|\frac{y_i-\hat{y}_i}{y_i}\right|
$$

**Keterangan:**
- $n$ = Jumlah data aktual yang digunakan dalam perhitungan.
- $y_i$ = Nilai aktual.
- $\hat{y}_i$ = Nilai hasil prediksi.
- $\left|\frac{y_i-\hat{y}_i}{y_i}\right|$ = Kesalahan relatif terhadap nilai aktual.

**Interpretasi:** Semakin kecil nilai MAPE, semakin kecil rata-rata kesalahan prediksi dalam bentuk persentase.

**Catatan:** MAPE tidak dapat dihitung secara normal ketika nilai aktual bernilai nol karena terjadi pembagian dengan nol. Dalam implementasi program ini, nilai aktual nol dikecualikan dari perhitungan MAPE.

### 8.4 Perbandingan Metrik Evaluasi

| Metrik | Tujuan Pengukuran | Satuan | Kriteria |
|---|---|---|---|
| MAE | Rata-rata kesalahan absolut | kWh | Semakin kecil semakin baik |
| RMSE | Kesalahan dengan penalti lebih besar untuk error besar | kWh | Semakin kecil semakin baik |
| MAPE | Rata-rata kesalahan relatif | Persen (%) | Semakin kecil semakin baik |

### 8.5 Penentuan Algoritma Terbaik

Penentuan algoritma terbaik dilakukan dengan membandingkan nilai MAE, RMSE, dan MAPE dari seluruh algoritma yang diuji, yaitu Decision Tree Regressor, Random Forest Regressor, SVR, ARIMA, dan LSTM.

Algoritma dengan nilai kesalahan yang lebih rendah menunjukkan performa prediksi yang lebih baik pada data pengujian. MAE dan RMSE digunakan untuk melihat besarnya kesalahan dalam satuan energi, sedangkan MAPE digunakan untuk melihat kesalahan relatif dalam bentuk persentase.

Hasil evaluasi ketiga metrik digunakan secara bersama-sama untuk memperoleh kesimpulan mengenai performa masing-masing algoritma.
Algoritma terbaik ditentukan berdasarkan hasil evaluasi pada data pengujian yang sama. Grafik aktual dan prediksi juga digunakan untuk membantu menganalisis kemampuan setiap algoritma dalam mengikuti pola konsumsi energi.

## 9. Ruang Lingkup dan Batasan Penelitian

1. Penelitian menggunakan dataset publik UCI Individual Household Electric Power Consumption.
2. Target prediksi adalah estimasi konsumsi energi listrik harian, bukan daya sesaat.
3. Algoritma yang dibandingkan terdiri dari Decision Tree, Random Forest, SVR, ARIMA, dan LSTM.
4. Evaluasi dilakukan menggunakan MAE, RMSE, dan MAPE.
5. Dataset berasal dari satu rumah tangga di Prancis sehingga belum tentu mewakili pola konsumsi listrik rumah tangga di Indonesia.
6. ESP32 dan PZEM-004T merupakan rancangan pengembangan implementasi sistem pengukuran energi. Integrasi perangkat keras perlu diuji secara terpisah sebelum diklaim sebagai hasil implementasi.
7. Model Machine Learning pada tahap penelitian ini dijalankan menggunakan Python pada komputer.

## 10. Arsitektur Sistem yang Direncanakan

```text
Beban Listrik Rumah Tangga
          |
          v
      PZEM-004T
          |
          v
        ESP32
          |
          v
     Wi-Fi / Internet
          |
          v
    Database / Server
          |
          v
   Pengolahan Data Python
          |
          v
     Machine Learning
          |
          v
   Prediksi Konsumsi Energi
          |
          v
     Hasil Evaluasi dan
       Visualisasi
```

## 11. Hasil yang Diharapkan

Penelitian ini diharapkan menghasilkan:

1. Program pengolahan dataset konsumsi energi listrik rumah tangga.
2. Implementasi lima algoritma Machine Learning untuk prediksi konsumsi energi.
3. Grafik perbandingan nilai aktual dan hasil prediksi masing-masing algoritma.
4. Tabel perbandingan MAE, RMSE, dan MAPE.
5. Kesimpulan mengenai algoritma yang memiliki performa terbaik berdasarkan hasil pengujian.
6. Rekomendasi pengembangan sistem Smart Energy Meter berbasis ESP32 dan PZEM-004T.
