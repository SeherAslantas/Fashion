
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import pickle as pkl
import os

from PIL import Image
from numpy.linalg import norm
from sklearn.neighbors import NearestNeighbors
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.layers import GlobalMaxPool2D
from tensorflow.keras.applications.resnet50 import ResNet50

st.set_page_config(
    page_title="Fashion Recommendation System",
    page_icon="👗",
    layout="wide"
)

st.title("👗 Fashion Recommendation System")
st.write("Upload a fashion image to find visually similar products.")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("fashion_model.h5", compile=False)

@st.cache_data
def load_data():
    with open("filenames.pkl", "rb") as f:
        filenames = pkl.load(f)

    with open("Images_features.pkl", "rb") as f:
        image_features = pkl.load(f)

    return filenames, np.array(image_features)

model = load_model()
filenames, image_features = load_data()

def extract_features_from_images(img, model):
    img = img.resize((224, 224))
    img_array = image.img_to_array(img)
    img_expand_dim = np.expand_dims(img_array, axis=0)
    img_preprocess = preprocess_input(img_expand_dim)

    result = model.predict(img_preprocess, verbose=0).flatten()
    norm_result = result / norm(result)

    return norm_result

neighbors = NearestNeighbors(
    n_neighbors=6,
    algorithm="brute",
    metric="euclidean"
)

neighbors.fit(image_features)

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    uploaded_image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded Image")
    st.image(uploaded_image, width=300)

    input_image = extract_features_from_images(uploaded_image, model)

    distance, indices = neighbors.kneighbors([input_image])

    st.subheader("Recommended Fashion Items")

    cols = st.columns(2)

    for i, idx in enumerate(indices[0][1:3]):
        img_path = os.path.relpath(
        filenames[idx].replace("\\\\?\\", ""),
        os.path.dirname(os.path.abspath(__file__))
          )
        img_path = img_path.replace("\\\\?\\", "")
        img_path = img_path.replace("\\", "/")

        recommended_image = Image.open(img_path).convert("RGB")

        with cols[i]:
            st.image(recommended_image, use_container_width=True)
            st.caption(f"Distance: {distance[0][i+1]:.3f}")

else:
    st.info("Please upload a fashion image.")
