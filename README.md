# Prediksi Kuat Tekan Beton

Aplikasi web berbasis Streamlit untuk memprediksi kuat tekan beton (*compressive strength*, dalam MPa) berdasarkan komposisi campuran dan umur beton menggunakan dataset **UCI Concrete Compressive Strength**.

## Keterangan Model
- **Dataset:** [UCI Concrete Compressive Strength](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) (1.030 sampel, 8 fitur numerik)
- **Algoritma:** Pipeline `StandardScaler` + `RandomForestRegressor`
- **File Model:** `concrete_strength_pipeline.joblib`
- **Evaluasi Model:**
  - MAE: `3.7844 MPa`
  - RMSE: `5.5284 MPa`
  - R²: `0.8814`

## Cara Menjalankan secara Lokal
1. Instal semua library yang diperlukan:
   ```bash
   pip install -r requirements.txt