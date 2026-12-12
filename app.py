import streamlit as st
from PIL import Image
from src.predict import load_detector, predict_image

st.set_page_config(
    page_title="DeepShield",
    page_icon="🔍",
    layout="centered"
)

st.title("DeepShield")
st.subheader("Deepfake & Morphed Image Detection")

st.write(
    "Upload an image to identify whether it is "
    "Real, Deepfake or Morphed."
)

@st.cache_resource
def get_model():
    return load_detector()

uploaded = st.file_uploader(
    "Upload your image",
    type=["jpg", "jpeg", "png"]
)

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, width=350)

    if st.button("Analyze Image", type="primary"):

        model, classes = get_model()

        result, probabilities = predict_image(
            image, model, classes
        )

        st.divider()

        st.subheader("Detection Result")

        if result == "real":
            st.success("Real Image Detected")
        else:
            st.error(f"{result.title()} Image Detected")

        st.metric(
            "Model Score",
            f"{probabilities[result]}%"
        )

        st.subheader("Class Probabilities")

        for cls, score in probabilities.items():
            st.write(f"{cls.title()}: {score}%")
            st.progress(score / 100)

        st.caption(
            "Experimental classification result. "
            "This is not forensic proof of authenticity."
        )