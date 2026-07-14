from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st


# ============================================================
# KONFIGURASI HALAMAN
# ============================================================

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)


# ============================================================
# PATH FILE
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model" / "final_student_performance_model.pkl"

METADATA_PATH = BASE_DIR / "model" / "final_model_metadata.json"


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


# ============================================================
# LOAD METADATA
# ============================================================

@st.cache_data
def load_metadata():
    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


try:
    model = load_model()
    metadata = load_metadata()

except Exception as error:
    st.error(f"Gagal memuat model: {error}")
    st.stop()


# ============================================================
# MAPPING DATA
# ============================================================

gender_options = {
    "Laki-laki": 0,
    "Perempuan": 1
}

ethnicity_options = {
    "Caucasian": 0,
    "African American": 1,
    "Asian": 2,
    "Other": 3
}

parental_education_options = {
    "Tidak Sekolah": 0,
    "SMA": 1,
    "Sebagian Perguruan Tinggi": 2,
    "Sarjana": 3,
    "Pendidikan Tinggi": 4
}

binary_options = {
    "Tidak": 0,
    "Ya": 1
}

parental_support_options = {
    "Tidak Ada": 0,
    "Rendah": 1,
    "Sedang": 2,
    "Tinggi": 3,
    "Sangat Tinggi": 4
}


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🎓 Student Performance")

menu = st.sidebar.radio(
    "Navigasi",
    [
        "Dashboard",
        "Prediksi Siswa",
        "Informasi Model"
    ]
)


# ============================================================
# DASHBOARD
# ============================================================

if menu == "Dashboard":

    st.title("🎓 Student Performance Prediction")

    st.write(
        "Aplikasi Machine Learning untuk memprediksi "
        "tingkat performa akademik siswa berdasarkan "
        "karakteristik akademik dan aktivitas siswa."
    )

    st.divider()

    metrics = metadata["metrics"]

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Model",
            metadata["model_name"]
        )

    with col2:
        st.metric(
            "Accuracy",
            f"{metrics['accuracy'] * 100:.2f}%"
        )

    with col3:
        st.metric(
            "Precision",
            f"{metrics['precision'] * 100:.2f}%"
        )

    with col4:
        st.metric(
            "F1 Score",
            f"{metrics['f1_score'] * 100:.2f}%"
        )

    st.divider()

    st.subheader("Tentang Aplikasi")

    st.info(
        """
        Aplikasi menggunakan model Random Forest yang telah
        melalui proses preprocessing, training, evaluasi,
        cross validation, dan hyperparameter tuning.

        Pengguna dapat memasukkan data siswa pada halaman
        Prediksi Siswa untuk mendapatkan prediksi GradeClass.
        """
    )


# ============================================================
# PREDIKSI SISWA
# ============================================================

elif menu == "Prediksi Siswa":

    st.title("🔮 Prediksi Performa Siswa")

    st.write(
        "Masukkan informasi siswa pada form berikut."
    )

    st.divider()


    col1, col2 = st.columns(2)


    with col1:

        age = st.number_input(
            "Umur",
            min_value=15,
            max_value=18,
            value=16
        )


        gender_label = st.selectbox(
            "Jenis Kelamin",
            list(gender_options.keys())
        )

        gender = gender_options[gender_label]


        ethnicity_label = st.selectbox(
            "Ethnicity",
            list(ethnicity_options.keys())
        )

        ethnicity = ethnicity_options[
            ethnicity_label
        ]


        parental_education_label = st.selectbox(
            "Pendidikan Orang Tua",
            list(parental_education_options.keys())
        )

        parental_education = parental_education_options[
            parental_education_label
        ]


        study_time = st.number_input(
            "Waktu Belajar per Minggu (Jam)",
            min_value=0.0,
            max_value=20.0,
            value=10.0,
            step=0.5
        )


        absences = st.number_input(
            "Jumlah Ketidakhadiran",
            min_value=0,
            max_value=30,
            value=5
        )


        tutoring_label = st.selectbox(
            "Mengikuti Bimbingan Belajar",
            list(binary_options.keys())
        )

        tutoring = binary_options[
            tutoring_label
        ]


    with col2:

        parental_support_label = st.selectbox(
            "Dukungan Orang Tua",
            list(parental_support_options.keys())
        )

        parental_support = parental_support_options[
            parental_support_label
        ]


        extracurricular_label = st.selectbox(
            "Mengikuti Ekstrakurikuler",
            list(binary_options.keys())
        )

        extracurricular = binary_options[
            extracurricular_label
        ]


        sports_label = st.selectbox(
            "Mengikuti Olahraga",
            list(binary_options.keys())
        )

        sports = binary_options[
            sports_label
        ]


        music_label = st.selectbox(
            "Mengikuti Kegiatan Musik",
            list(binary_options.keys())
        )

        music = binary_options[
            music_label
        ]


        volunteering_label = st.selectbox(
            "Mengikuti Kegiatan Sukarela",
            list(binary_options.keys())
        )

        volunteering = binary_options[
            volunteering_label
        ]


        gpa = st.number_input(
            "GPA",
            min_value=0.0,
            max_value=4.0,
            value=2.5,
            step=0.01
        )


    st.divider()


    if st.button(
        "🔍 Prediksi Performa Siswa",
        type="primary",
        use_container_width=True
    ):

        input_data = pd.DataFrame([{

            "Age": age,

            "Gender": gender,

            "Ethnicity": ethnicity,

            "ParentalEducation":
                parental_education,

            "StudyTimeWeekly":
                study_time,

            "Absences":
                absences,

            "Tutoring":
                tutoring,

            "ParentalSupport":
                parental_support,

            "Extracurricular":
                extracurricular,

            "Sports":
                sports,

            "Music":
                music,

            "Volunteering":
                volunteering,

            "GPA":
                gpa

        }])


        # Pastikan urutan feature sama dengan training

        input_data = input_data[
            metadata["features"]
        ]


        prediction = model.predict(
            input_data
        )[0]


        probabilities = model.predict_proba(
            input_data
        )[0]


        prediction_int = int(
            float(prediction)
        )


        grade_mapping = metadata[
            "grade_mapping"
        ]


        grade_description = metadata[
            "grade_description"
        ]


        predicted_grade = grade_mapping[
            str(prediction_int)
        ]


        description = grade_description[
            str(prediction_int)
        ]


        confidence = probabilities.max()


        st.success(
            "Prediksi berhasil dilakukan."
        )


        st.subheader(
            "Hasil Prediksi"
        )


        result1, result2, result3 = st.columns(3)


        with result1:

            st.metric(
                "Grade",
                predicted_grade
            )


        with result2:

            st.metric(
                "Kategori",
                description
            )


        with result3:

            st.metric(
                "Confidence",
                f"{confidence * 100:.2f}%"
            )


        st.subheader(
            "Probabilitas Setiap Grade"
        )


        classifier_classes = (
            model
            .named_steps["classifier"]
            .classes_
        )


        probability_df = pd.DataFrame({

            "GradeClass":
                classifier_classes,

            "Probability":
                probabilities

        })


        probability_df["GradeClass"] = (
            probability_df["GradeClass"]
            .astype(float)
            .astype(int)
        )


        probability_df["Grade"] = (

            probability_df[
                "GradeClass"
            ]

            .astype(str)

            .map(grade_mapping)

        )


        probability_df["Probability (%)"] = (

            probability_df[
                "Probability"
            ]

            * 100

        )


        probability_df = probability_df[

            [
                "Grade",
                "Probability (%)"
            ]

        ]


        st.dataframe(
            probability_df,
            use_container_width=True,
            hide_index=True
        )


        chart_data = (
            probability_df
            .set_index("Grade")
        )


        st.bar_chart(
            chart_data
        )


# ============================================================
# INFORMASI MODEL
# ============================================================

elif menu == "Informasi Model":

    st.title("🤖 Informasi Model Machine Learning")

    st.subheader("Model Final")

    st.write(
        "**Model:**",
        metadata["model_name"]
    )

    st.write(
        "**Versi:**",
        metadata["model_version"]
    )


    st.divider()


    st.subheader("Hasil Evaluasi")


    metrics = metadata["metrics"]


    col1, col2 = st.columns(2)


    with col1:

        st.metric(
            "Accuracy",
            f"{metrics['accuracy'] * 100:.2f}%"
        )

        st.metric(
            "Recall",
            f"{metrics['recall'] * 100:.2f}%"
        )


    with col2:

        st.metric(
            "Precision",
            f"{metrics['precision'] * 100:.2f}%"
        )

        st.metric(
            "F1 Score",
            f"{metrics['f1_score'] * 100:.2f}%"
        )


    st.divider()


    st.subheader("Feature Model")


    feature_df = pd.DataFrame({

        "No":
            range(
                1,
                len(metadata["features"]) + 1
            ),

        "Feature":
            metadata["features"]

    })


    st.dataframe(
        feature_df,
        use_container_width=True,
        hide_index=True
    )


    st.divider()


    st.subheader(
        "Hyperparameter Model Terbaik"
    )


    parameter_df = pd.DataFrame(

        metadata[
            "best_parameters"
        ].items(),

        columns=[
            "Parameter",
            "Value"
        ]

    )


    st.dataframe(
        parameter_df,
        use_container_width=True,
        hide_index=True
    )