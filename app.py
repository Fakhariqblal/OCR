import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


@st.cache_resource
def load_ocr():
    model_name = "microsoft/trocr-base-handwritten"
    processor = TrOCRProcessor.from_pretrained(model_name)
    model = VisionEncoderDecoderModel.from_pretrained(model_name)
    model.eval()
    return processor, model


def split_into_lines(image, ink_mode):
    rgb = np.asarray(image)

    if ink_mode == "Blue pen":
        # Use signed numbers so color subtraction works correctly.
        colors = rgb.astype(np.int16)
        red = colors[:, :, 0]
        green = colors[:, :, 1]
        blue = colors[:, :, 2]

        # Find blue handwriting while ignoring gray rules and the red margin.
        ink = (blue > red + 12) & (blue > green + 5)
    else:
        # For dark handwriting on plain, light paper.
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        _, mask = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        ink = mask > 0

    # Count ink pixels across each row to find lines of handwriting.
    min_ink = max(3, image.width // 200)
    rows = np.flatnonzero(ink.sum(axis=1) >= min_ink)

    if rows.size == 0:
        return []

    gap = max(3, image.height // 250)
    breaks = np.flatnonzero(np.diff(rows) > gap) + 1
    groups = np.split(rows, breaks)

    lines = []
    for group in groups:
        first_row = int(group[0])
        last_row = int(group[-1])

        # Crop around the writing so the dark border stays out of the OCR input.
        columns = np.flatnonzero(ink[first_row:last_row + 1].any(axis=0))
        left = max(0, int(columns[0]) - 3)
        right = min(image.width, int(columns[-1]) + 4)
        top = max(0, first_row - 2)
        bottom = min(image.height, last_row + 3)

        lines.append(image.crop((left, top, right, bottom)))

    return lines


def read_lines(lines):
    processor, model = load_ocr()
    results = []

    with torch.inference_mode():
        for line in lines:
            pixels = processor(images=line, return_tensors="pt").pixel_values
            output_ids = model.generate(pixels, max_new_tokens=128)
            text = processor.batch_decode(
                output_ids, skip_special_tokens=True
            )[0]
            results.append(text.strip())

    return "\n".join(results)


def clear_result():
    st.session_state.pop("page_text", None)


st.title("Handwritten notes reader")

source = st.radio(
    "Image source",
    ["Upload a photo", "Use camera"],
    on_change=clear_result,
)

if source == "Upload a photo":
    photo = st.file_uploader(
        "Choose a photo",
        type=["jpg", "jpeg", "png"],
        on_change=clear_result,
    )
else:
    photo = st.camera_input("Take a picture", on_change=clear_result)

if photo is not None:
    photo.seek(0)
    with Image.open(photo) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")

    st.image(image, caption="Your page")

    ink_mode = st.radio(
        "Handwriting type",
        ["Blue pen", "Dark ink on plain paper"],
        on_change=clear_result,
    )

    lines = split_into_lines(image, ink_mode)
    st.write(f"Detected lines: {len(lines)}")

    if lines:
        with st.expander("Preview detected lines"):
            for number, line in enumerate(lines, start=1):
                st.image(line, caption=f"Line {number}")

        if st.button("Read handwriting"):
            with st.spinner("Reading handwriting..."):
                st.session_state["page_text"] = read_lines(lines)
    else:
        st.warning("No lines detected. Try the other handwriting type.")

    if "page_text" in st.session_state:
        st.text_area("Editable page text", key="page_text", height=300) 