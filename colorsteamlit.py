import streamlit as st
import cv2
import numpy as np

# Page configuration
st.set_page_config(page_title="OpenCV HSV Color Detector", layout="wide")

st.title("📸 OpenCV HSV Color Segmentation")
st.markdown("Use the sidebar to toggle between different color masks defined in your local scripts.")

# --- Sidebar Controls ---
st.sidebar.header("Control Panel")
filter_option = st.sidebar.selectbox(
    "Choose a Color Filter:",
    ("Original Feed", "Red Mask", "Blue Mask", "Green Mask", "Every color except white")
)

# Start/Stop toggle
run_webcam = st.sidebar.checkbox("Start Webcam", value=True)

# Placeholder for the video feed
frame_placeholder = st.empty()

# --- OpenCV Video Capture ---
# 0 is usually the default webcam
cap = cv2.VideoCapture(0)

while run_webcam:
    ret, frame = cap.read()
    if not ret:
        st.error("Failed to access the webcam. Please check your connection.")
        break

    # Streamlit displays images in RGB, but OpenCV reads in BGR
    # We convert BGR to RGB for correct display
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Create the HSV version for masking
    hsv_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2HSV)

    # Apply masks based on your provided coordinate logic
    if filter_option == "Red Mask":
        # logic from CV2_ Red color mask.py
        low_red = np.array([161, 155, 84])
        high_red = np.array([179, 255, 255])
        mask = cv2.inRange(hsv_frame, low_red, high_red)
        display_frame = cv2.bitwise_and(rgb_frame, rgb_frame, mask=mask)

    elif filter_option == "Blue Mask":
        # logic from CV3_ Blue color mask.py
        low_blue = np.array([94, 80, 2])
        high_blue = np.array([126, 255, 255])
        mask = cv2.inRange(hsv_frame, low_blue, high_blue)
        display_frame = cv2.bitwise_and(rgb_frame, rgb_frame, mask=mask)

    elif filter_option == "Green Mask":
        # logic from CV4_ Green color mask.py
        low_green = np.array([40, 100, 100])
        high_green = np.array([102, 255, 255])
        mask = cv2.inRange(hsv_frame, low_green, high_green)
        display_frame = cv2.bitwise_and(rgb_frame, rgb_frame, mask=mask)

    elif filter_option == "Every color except white":
        # logic from CV5_ Every color except white mask.py
        low = np.array([0, 42, 0])
        high = np.array([179, 255, 255])
        mask = cv2.inRange(hsv_frame, low, high)
        display_frame = cv2.bitwise_and(rgb_frame, rgb_frame, mask=mask)

    else:
        display_frame = rgb_frame

    # Update the frame in the browser
    frame_placeholder.image(display_frame, channels="RGB")

# Cleanup
cap.release()
cv2.destroyAllWindows()