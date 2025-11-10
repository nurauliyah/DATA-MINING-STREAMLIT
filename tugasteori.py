import streamlit as st
import pickle
import numpy as np

# ==============================
# 1. Load Model
# ==============================
with open('DATA MINING AUL.pkcls', 'rb') as file:
    model = pickle.load(file)

# ==============================
# 2. Judul Aplikasi
# ==============================
st.title("🌼 Prediksi Jenis Bunga Iris")
st.write("Masukkan empat fitur di bawah ini untuk mengetahui jenis bunga iris berdasarkan model yang telah dilatih di Orange Data Mining.")

# ==============================
# 3. Input Fitur
# ==============================
st.header("Input Data Bunga")

sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, step=0.1)
sepal_width = st.number_input("Sepal Width (cm)", min_value=0.0, step=0.1)
petal_length = st.number_input("Petal Length (cm)", min_value=0.0, step=0.1)
petal_width = st.number_input("Petal Width (cm)", min_value=0.0, step=0.1)

# ==============================
# 4. Tombol Prediksi
# ==============================
if st.button("🔍 Lihat Hasil Prediksi"):
    try:
        import Orange
        from Orange.data import Table, Domain, ContinuousVariable

        # Buat domain data sesuai fitur
        domain = Domain([
            ContinuousVariable("sepal length"),
            ContinuousVariable("sepal width"),
            ContinuousVariable("petal length"),
            ContinuousVariable("petal width")
        ])

        # Masukkan data input user ke dalam tabel Orange
        test_data = Table(domain, [[sepal_length, sepal_width, petal_length, petal_width]])

        # Prediksi menggunakan model Orange
        prediction = model(test_data)
        pred_label = str(prediction[0])

    except ImportError:
        # Jika Orange tidak terinstal, fallback ke scikit-learn
        features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
        prediction = model.predict(features)
        label_map = {
            0: "Iris Setosa",
            1: "Iris Versicolor",
            2: "Iris Virginica"
        }
        pred_label = label_map.get(prediction[0], str(prediction[0]))

    # ==============================
    # 5. Tampilkan Hasil Prediksi
    # ==============================
    st.subheader("🌸 Hasil Prediksi:")
    st.success(f"Jenis bunga yang diprediksi adalah: **{pred_label}**")

    st.write("📊 Data yang Anda masukkan:")
    st.json({
        "Sepal Length": sepal_length,
        "Sepal Width": sepal_width,
        "Petal Length": petal_length,
        "Petal Width": petal_width
    })
