import streamlit as st
import pandas as pd
import joblib


st.set_page_config(
    page_title="Mental Health Score Predictor",
    page_icon="🧠",
    layout="centered"
)


@st.cache_resource
def load_model():
    return joblib.load("Mental_Health_Model.pkl")


model = load_model()


st.title("🧠 Mental Health Score Predictor")

st.write(
    "Enter the information below to predict the Mental Health Score."
)


st.subheader("👤 Personal Information")

age = st.number_input(
    "Age",
    min_value=10,
    max_value=100,
    value=20
)

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

academic_level = st.selectbox(
    "Academic Level",
    ["High School", "Undergraduate", "Graduate"]
)

grouped_country = st.selectbox(
    "Country",
    [
        "Other",
        "India",
        "USA",
        "Canada",
        "Australia",
        "UK",
        "Germany",
        "Mexico",
        "Turkey",
        "France"
    ]
)


st.subheader("📱 Digital Usage")

avg_daily_usage = st.number_input(
    "Average Daily Usage Hours",
    min_value=0.0,
    max_value=24.0,
    value=5.0,
    step=0.1
)

daily_unlocks = st.number_input(
    "Daily Unlocks",
    min_value=0,
    max_value=500,
    value=50
)

most_used_platform = st.selectbox(
    "Most Used Platform",
    [
        "Facebook",
        "Instagram",
        "KakaoTalk",
        "LINE",
        "LinkedIn",
        "Snapchat",
        "TikTok",
        "Twitter",
        "VKontakte",
        "WeChat",
        "WhatsApp",
        "YouTube"
    ]
)

purpose_of_use = st.selectbox(
    "Purpose of Use",
    [
        "Entertainment",
        "News",
        "Educational",
        "Networking"
    ]
)


st.subheader("🌱 Lifestyle")

study_hours = st.number_input(
    "Study Hours",
    min_value=0.0,
    max_value=24.0,
    value=5.0,
    step=0.1
)

physical_activity = st.number_input(
    "Physical Activity Hours",
    min_value=0.0,
    max_value=24.0,
    value=1.0,
    step=0.1
)

sleep_hours = st.number_input(
    "Sleep Hours Per Night",
    min_value=0.0,
    max_value=24.0,
    value=7.0,
    step=0.1
)

stress_level = st.selectbox(
    "Stress Level",
    [
        "Low",
        "Medium",
        "High",
        "Very High"
    ]
)


if st.button("🔮 Predict Mental Health Score"):

    input_data = pd.DataFrame({
        "Study_Hours": [study_hours],
        "Age": [age],
        "Avg_Daily_Usage_Hours": [avg_daily_usage],
        "Daily_Unlocks": [daily_unlocks],
        "Physical_Activity_Hours": [physical_activity],
        "Sleep_Hours_Per_Night": [sleep_hours],
        "Stress_Level": [stress_level],
        "Gender": [gender],
        "Academic_Level": [academic_level],
        "Most_Used_Platform": [most_used_platform],
        "Purpose_Of_Use": [purpose_of_use],
        "grouped_country": [grouped_country]
    })

    try:

        prediction = model.predict(input_data)[0]

        dataset_min = 3.6
        dataset_avg = 6.23
        dataset_max = 9.6


        if prediction < 5.0:
            category = "Low"
            message = (
                "The predicted score is in the lower range "
                "of the dataset."
            )

        elif prediction < dataset_avg:
            category = "Below Average"
            message = (
                "The predicted score is below the "
                "dataset average."
            )

        elif prediction < 7.5:
            category = "Average"
            message = (
                "The predicted score is around the "
                "average range of the dataset."
            )

        elif prediction < 8.5:
            category = "Good"
            message = (
                "The predicted score is above the "
                "dataset average."
            )

        else:
            category = "High"
            message = (
                "The predicted score is in the higher "
                "range of the dataset."
            )


        st.success("✅ Prediction Completed!")


        st.metric(
            label="🧠 Predicted Mental Health Score",
            value=f"{prediction:.2f}"
        )


        st.subheader(f"📊 Category: {category}")


        difference = prediction - dataset_avg

        if difference < 0:

            st.info(
                f"Your predicted score is "
                f"**{abs(difference):.2f} points below** "
                f"the dataset average of **{dataset_avg}**."
            )

        elif difference > 0:

            st.info(
                f"Your predicted score is "
                f"**{difference:.2f} points above** "
                f"the dataset average of **{dataset_avg}**."
            )

        else:

            st.info(
                f"Your predicted score is equal to the "
                f"dataset average of **{dataset_avg}**."
            )


        st.write("### 📈 Score Position")

        progress = (prediction - dataset_min) / (
            dataset_max - dataset_min
        )

        progress = max(0.0, min(progress, 1.0))

        st.progress(progress)

        st.caption(
            f"Dataset range: {dataset_min} – {dataset_max} "
            f"| Average: {dataset_avg}"
        )


        st.write("### 💡 Interpretation")

        st.write(message)


        st.write("### 📋 Score Guide")

        st.write(
            """
            **3.6 – 5.0:** Low  
            
            **5.0 – 6.23:** Below Average  
            
            **6.23 – 7.5:** Average  
            
            **7.5 – 8.5:** Good  
            
            **8.5 – 9.6:** High
            """
        )


        st.warning(
            "⚠️ This prediction is based on patterns learned "
            "from the dataset. It is intended for educational "
            "and analytical purposes only and should not be "
            "considered a medical diagnosis."
        )


    except Exception as e:

        st.error("❌ Prediction failed.")

        st.exception(e)