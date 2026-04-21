import streamlit as st
import cv2
import numpy as np
from PIL import Image
from algorithms.image_stitching import ImageStitcher
from fault_detection.equipment_detector import EquipmentDetector

st.set_page_config(page_title="电气设备识别系统", layout="wide")
st.title("🔧 红外电气设备识别系统")

mode = st.sidebar.radio("选择功能", ["📷 设备识别", "🖼️ 图像拼接"])

if mode == "📷 设备识别":
    st.header("电气设备识别")
    uploaded_file = st.file_uploader("上传红外图像", type=["jpg", "png", "jpeg"])

    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption="原始图像", use_container_width=True)

        if st.button("开始识别"):
            with st.spinner("识别中..."):
                img_np = np.array(image)
                img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                detector = EquipmentDetector()
                detections, annotated = detector.detect(img_bgr)

                if annotated is not None:
                    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                    st.image(annotated_rgb, caption="识别结果", use_container_width=True)
                st.success(detector.get_detection_summary(detections))

elif mode == "🖼️ 图像拼接":
    st.header("多图全景拼接")
    uploaded_files = st.file_uploader("上传多张图像", type=["jpg", "png", "jpeg"],
                                      accept_multiple_files=True)

    if uploaded_files and len(uploaded_files) >= 2:
        if st.button("开始拼接"):
            with st.spinner("拼接中..."):
                images = []
                for file in uploaded_files:
                    img = Image.open(file)
                    img_np = np.array(img)
                    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                    images.append(img_bgr)

                stitcher = ImageStitcher()
                result = stitcher.stitch_images(images, mode='auto')

                if result is not None:
                    result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
                    st.image(result_rgb, caption="拼接结果", use_container_width=True)
                    st.success("拼接成功！")