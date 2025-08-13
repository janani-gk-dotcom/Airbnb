import streamlit as st
import pandas as pd
import joblib

def run_app():
    st.title("NYC Airbnb Price Predictor")
    model = joblib.load("model.pkl", mmap_mode='r')

    meta_df = pd.read_csv("meta_data.csv")

    ng = st.selectbox("Neighbourhood Group", meta_df["neighbourhood_group"].unique())
    n_options = meta_df[meta_df["neighbourhood_group"] == ng]["neighbourhood"].unique()
    n = st.selectbox("Neighbourhood", n_options)
    rt = st.selectbox("Room Type", meta_df["room_type"].unique())
    nights = st.number_input("How many nights to stay?", min_value=1, value=3)

    if st.button("Predict Price"):
        input_df = pd.DataFrame([[ng, n, rt, nights]], columns=["neighbourhood_group", "neighbourhood", "room_type", "minimum_nights"])
        price_per_night = model.predict(input_df)[0]
        total_price = price_per_night * nights

        match = meta_df[(meta_df.neighbourhood_group == ng) &
                        (meta_df.neighbourhood == n) &
                        (meta_df.room_type == rt)]

        host_name = match["host_name"].mode()[0] if not match.empty else "Unknown"
        popularity = match["popularity"].mean() if not match.empty else 0

        st.success(f"Estimated Total Price: ${total_price:.2f}")
        st.write(f"**Host Name:** {host_name}")
        st.write(f"**Popularity Score (based on reviews):** {popularity:.0f}")

if __name__ == "__main__":
    run_app()
