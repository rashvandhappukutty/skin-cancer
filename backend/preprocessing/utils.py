import cv2
import numpy as np

def remove_hair(image):
    """
    Apply DullRazor algorithm for hair removal from dermoscopic images.
    """
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Black hat filter (to highlight hair)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    
    # Threshold the blackhat image
    _, threshold = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)
    
    # Inpaint the original image using the mask
    result = cv2.inpaint(image, threshold, 1, cv2.INPAINT_TELEA)
    
    return result

def normalize_image(image, size=(224, 224)):
    """
    Resize and normalize image for CNN input.
    """
    image = cv2.resize(image, size)
    image = image.astype(np.float32) / 255.0
    return image
