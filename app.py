import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
from streamlit_drawable_canvas import st_canvas

model = tf.keras.models.load_model("digit_model.keras")

st.title("Handwritten Digit Recognition")

# create canvas state
if "canvas_key" not in st.session_state:
    st.session_state.canvas_key = "canvas"

canvas_result = st_canvas(
    fill_color="black",
    stroke_width=15,
    stroke_color="white",
    background_color="black",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key=st.session_state.canvas_key
)

if canvas_result.image_data is not None:

    img = canvas_result.image_data[:,:,0]

    img = Image.fromarray(img.astype("uint8")).convert("L")
    img = img.resize((28,28))
    st.image(img, caption="Processed Image", width=200)
    img_array = np.array(img)/255.0
    img_array = img_array.reshape(1,28,28,1)

    prediction = model.predict(img_array)

    digit = np.argmax(prediction)
    confidence = np.max(prediction)

    st.write("Predicted Digit:", digit)
    st.write("Confidence:", confidence)

# Clear button
if st.button("Clear Canvas"):
    st.session_state.canvas_key = "canvas" + str(np.random.randint(0,10000))
