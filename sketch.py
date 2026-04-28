import cv2
import numpy as np

def sketch_transform(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7,7), 0)
    edges = cv2.Canny(blur, 10, 80)
    _, mask = cv2.threshold(edges, 30, 255, cv2.THRESH_BINARY_INV)
    return mask

cam = cv2.VideoCapture(0)

ret, frame = cam.read()
r = cv2.selectROI("Select ROI", frame)

while True:
    ret, frame = cam.read()

    x, y, w, h = map(int, r)
    roi = frame[y:y+h, x:x+w]

    sketch = sketch_transform(roi)

    cv2.imshow("Sketch", sketch)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()