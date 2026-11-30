import cv2
from matplotlib import contour
import numpy as np

img= cv2.imread("2.png", cv2.IMREAD_COLOR)
gray= cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blurred= cv2.GaussianBlur(gray, (5, 5), 0)
ret,thresh = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)
contours,hierarchy = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

cv2.drawContours(img, contours, -1, (0, 240, 0), 2)
cv2.imshow("Contours", img)
cv2.waitKey(0)
cv2.destroyAllWindows()