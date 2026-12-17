import cv2
import numpy as np

img = cv2.imread('images/V1.jpg')

if img is None:
    raise FileNotFoundError('Slika nije pronadjena.')

print('Dimenzije slike:', img.shape)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

blue = img[:, :, 0]
green = img[:, :, 1]
red = img[:, :, 2]

def contrast_stretching(x):
    return (np.tanh(5*(x-0.2))+1)/2

red_stretched = contrast_stretching(red/255)
red_root = (red/255)**0.5
red_power = (red/255)**2

power = (red_power*255).astype(np.uint8)

gaussian_3 = cv2.GaussianBlur(power, (3,3), 1)
gaussian_5 = cv2.GaussianBlur(power, (5,5), 1.5)
gaussian_9 = cv2.GaussianBlur(power, (9,9), 2)

median_3 = cv2.medianBlur(power, 3)
median_5 = cv2.medianBlur(power, 5)
median_9 = cv2.medianBlur(power, 9)

# Globalna binarizacija sa razlicitim pragovima
_, global_30 = cv2.threshold(median_9, 30, 255, cv2.THRESH_BINARY)
_, global_50 = cv2.threshold(median_9, 50, 255, cv2.THRESH_BINARY)
_, global_70 = cv2.threshold(median_9, 70, 255, cv2.THRESH_BINARY)

# Adaptivna Mean binarizacija
adaptive_mean = cv2.adaptiveThreshold(
    median_9,
    255,
    cv2.ADAPTIVE_THRESH_MEAN_C,
    cv2.THRESH_BINARY,
    51,
    -5
)

# Adaptivna Gaussian binarizacija
adaptive_gaussian = cv2.adaptiveThreshold(
    median_9,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    51,
    -5
)

# Prikaz rezultata
cv2.imshow('Global 30', cv2.resize(global_30, (800, 505)))
cv2.imshow('Global 50', cv2.resize(global_50, (800, 505)))
cv2.imshow('Global 70', cv2.resize(global_70, (800, 505)))

cv2.imshow('Adaptive Mean',
           cv2.resize(adaptive_mean, (800, 505)))

cv2.imshow('Adaptive Gaussian',
           cv2.resize(adaptive_gaussian, (800, 505)))

cv2.waitKey(0)
cv2.destroyAllWindows()