import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
start = time.time()
def show_image(title, image):
    cv2.imshow(title, image)
def show_image(title, img):
    plt.figure(figsize=(6,6))
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if
len(img.shape) == 3 else img, cmap='gray')
    plt.title(title)
    plt.axis('off')
    plt.show(block=True)

#Load image
image_path = "C:/Users/user/Downloads/Image_00015.bmp"
original_image = cv2.imread(image_path, cv2.IMREAD_COLOR)
if original_image is None:
    print("Image is not uploaded (original_image is None)")
else:
    show_image("Original Image", original_image)

#Grayscale image
gray = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)

#CLAHE image
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
clahe_img = clahe.apply(gray)

#Gaussian Blur image
blur = cv2.GaussianBlur(clahe_img, (5,5), 0)

show_image("Contrast Enhancement Image", clahe.apply(gray))
show_image("Blur Image", blur)

#Global Thresholding
_, binary = cv2.threshold(blur, 127, 255, cv2.THRESH_BINARY)
show_image("Binary Image", binary)

#Detect and remove big objects
num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
filtered_image = np.zeros_like(binary)
for i in range(1, num_labels):
    if stats[i, cv2.CC_STAT_AREA] > 12:
        filtered_image[labels == i] = 255
show_image("Filtered Binary Image", filtered_image)

#AND operation
and_result = cv2.bitwise_xor(binary, filtered_image)
show_image("AND Operation on Filtered Binary Images", and_result)

num_dots, dot_labels, dot_stats, dot_centroids = cv2.connectedComponentsWithStats(and_result, connectivity=8)
dot_count = num_dots - 1
print(f"Number of detected dots in AND result: {dot_count}")

final_result = original_image.copy()
final_result[and_result > 0] = [0, 0, 255]
show_image("Final Result", final_result)
end_time = time.time()
total_time = end_time - start
print(f"Total Time: {total_time:.4f} seconds")