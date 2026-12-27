import streamlit as st
import pandas as pd
import numpy as np

from io import StringIO

st.write("Creating a PhotoTaker")


enable = st.checkbox("Enable camera")
picture = st.camera_input("Take a picture", disabled=not enable)

if picture:
    st.image(picture)


st.write("Upload Photos")
  
uploaded_file = st.file_uploader("Choose a file")
if uploaded_file is not None: 
    st.image(uploaded_file)
