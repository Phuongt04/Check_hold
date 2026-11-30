import cv2
import numpy as np


def resize_image(image: np.ndarray, scale: float = 0.5) -> np.ndarray:
   
    if image is None or image.size == 0:
        raise ValueError("image must not be empty")
    if scale <= 0:
        raise ValueError("scale must be greater than zero")

    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=interpolation)

def detect_circular_holes(
    image: np.ndarray,
    min_radius: int = 30,
    max_radius: int = 70,
    param2: int = 70,
) -> np.ndarray:
    if image is None or image.size == 0:
        raise ValueError("image must not be empty")

    if min_radius < 0 or max_radius < min_radius:
        raise ValueError("radius limits must be non-negative and max_radius >= min_radius")
    if param2 <= 0:
        raise ValueError("param2 must be greater than zero")
    
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 7))
    equalized = clahe.apply(gray)
   
    circles = cv2.HoughCircles(
        equalized,
        cv2.HOUGH_GRADIENT,
        dp=1.3,
        minDist=70,
        param1=75,
        param2=param2,
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    equalized=cv2.resize(equalized, (0, 0), fx=0.5, fy=0.5)
    cv2.imshow("Equalized", equalized)
    if circles is None:
        return np.empty((0, 3), dtype=int)
    return np.round(circles[0]).astype(int)


def main(image_path: str = "2.png") -> None:
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    
    circles = detect_circular_holes(image)
    
    output = image.copy()
    for i in range(len(circles)):
        x, y, radius = circles[i]
        text=f"Hole {i + 1}"
        cv2.putText(output, text, (x - 50, y - radius - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2)
    for x, y, radius in circles:
        
        cv2.circle(output, (x, y), radius, (0, 255, 0), 4)
        cv2.circle(output, (x, y), 2, (0, 0, 255), -1)

    print(f"Number of circular holes: {len(circles)}")
    
    cv2.imshow("Circular holes", resize_image(output))
    
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
