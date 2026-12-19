import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Kuat Tekan Beton",
    page_icon="🏗️",
    layout="centered",
)

MODEL_PATH = "concrete_strength_pipeline.joblib"

# Nama kolom standar UCI Concrete Compressive Strength
FEATURE_COLS = [
    "Cement",
    "Blast Furnace Slag",
    "Fly Ash",
    "Water",
    "Superplasticizer",
    "Coarse Aggregate",
    "Fine Aggregate",
    "Age",
]


@st.cache_resource
def muat_model(path: str):
    return joblib.load(path)


st.title("🏗️ Prediksi Kuat Tekan Beton")
st.write(
    "Masukkan komposisi campuran beton dan umur beton (hari) untuk memprediksi "
    "kuat tekan beton (*compressive strength*, dalam **MPa**)."
)

# Muat model dengan penanganan error file tidak ditemukan
try:
    model = muat_model(MODEL_PATH)
except FileNotFoundError:
    st.error(
        f"File model '{MODEL_PATH}' tidak ditemukan. "
        "Pastikan file berada satu folder dengan aplikasi."
    )
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

# Form input 8 atribut (2 kolom agar rapi)
col1, col2 = st.columns(2)
with col1:
    cement = st.number_input("Cement (kg/m³)", min_value=0.0, max_value=1000.0, value=300.0, step=10.0)
    slag = st.number_input("Blast Furnace Slag (kg/m³)", min_value=0.0, max_value=500.0, value=0.0, step=5.0)
    fly_ash = st.number_input("Fly Ash (kg/m³)", min_value=0.0, max_value=500.0, value=0.0, step=5.0)
    water = st.number_input("Water (kg/m³)", min_value=0.0, max_value=400.0, value=180.0, step=5.0)

with col2:
    superplasticizer = st.number_input("Superplasticizer (kg/m³)", min_value=0.0, max_value=50.0, value=5.0, step=0.5)
    coarse_agg = st.number_input("Coarse Aggregate (kg/m³)", min_value=0.0, max_value=1500.0, value=950.0, step=10.0)
    fine_agg = st.number_input("Fine Aggregate (kg/m³)", min_value=0.0, max_value=1500.0, value=750.0, step=10.0)
    age = st.number_input("Age (hari)", min_value=1, max_value=365, value=28, step=1)

if st.button("Prediksi Kuat Tekan"):
    # Validasi input dasar
    if cement == 0 and water == 0:
        st.error("Nilai Cement dan Water tidak boleh keduanya 0.")
        st.stop()
    if water == 0:
        st.warning("Water bernilai 0 kg/m³ jarang terjadi pada campuran beton normal; prediksi mungkin kurang akurat.")

    # Peringatan rentang data latih UCI yang umum
    out_of_range = []
    if not (102.0 <= cement <= 540.0):
        out_of_range.append("Cement")
    if not (121.8 <= water <= 247.0):
        out_of_range.append("Water")
    if not (801.0 <= coarse_agg <= 1145.0):
        out_of_range.append("Coarse Aggregate")
    if not (594.0 <= fine_agg <= 992.6):
        out_of_range.append("Fine Aggregate")
    if out_of_range:
        st.warning(
            f"Nilai {', '.join(out_of_range)} berada di luar rentang umum data latih. "
            "Hasil prediksi bersifat ekstrapolasi."
        )

    data_input = pd.DataFrame(
        [[cement, slag, fly_ash, water, superplasticizer, coarse_agg, fine_agg, age]],
        columns=FEATURE_COLS,
    )

    try:
        hasil = float(model.predict(data_input)[0])
        hasil_clamped = max(0.0, hasil)

        st.subheader("Hasil Prediksi")
        st.metric("Prediksi Kuat Tekan Beton", f"{hasil_clamped:.2f} MPa")

        if hasil_clamped < 20:
            st.info("Kategori indikatif: Beton mutu rendah (< 20 MPa).")
        elif hasil_clamped <= 40:
            st.success("Kategori indikatif: Beton mutu sedang (20–40 MPa).")
        else:
            st.success("Kategori indikatif: Beton mutu tinggi (> 40 MPa).")

        # Visualisasi ringkas komposisi material (kg/m³)
        st.subheader("Visualisasi Komposisi Campuran (kg/m³)")
        komposisi_df = pd.DataFrame(
            {
                "Komponen": [
                    "Cement",
                    "Slag",
                    "Fly Ash",
                    "Water",
                    "Superplasticizer",
                    "Coarse Agg",
                    "Fine Agg",
                ],
                "Nilai (kg/m³)": [
                    cement,
                    slag,
                    fly_ash,
                    water,
                    superplasticizer,
                    coarse_agg,
                    fine_agg,
                ],
            }
        ).set_index("Komponen")
        st.bar_chart(komposisi_df)

    except Exception as e:
        st.error(f"Terjadi kegagalan saat melakukan prediksi: {e}")

# Informasi singkat model (poin 3c)
with st.expander("ℹ️ Informasi Model & Dataset"):
    st.markdown(
        """
        - **Dataset:** UCI Concrete Compressive Strength (1.030 sampel, 8 fitur numerik)
        - **Pipeline Model:** Disimpan sebagai `concrete_strength_pipeline.joblib`
        - **Metrik Evaluasi:** MAE = `3.7844 MPa` | RMSE = `5.5284 MPa` | R² = `0.8814`
        """
    )

st.caption(
    "Hasil merupakan estimasi model regresi berdasarkan pola data latih UCI, "
    "bukan pengganti pengujian laboratorium."
)