import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import urllib.request
import torch
import torch.nn.functional as F
# Function to display images
def show_image(title, img):
    plt.figure(figsize=(6,6))
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if len(img.shape) == 3 else img, cmap='gray')
    plt.title(title)
    plt.axis('off')
    plt.show(block=True)

# Load the original image from URL
image_path = "Lab02_Fish_under_water.jpg"
original_image = cv2.imread(image_path, cv2.IMREAD_COLOR)

if original_image is None:
    print("Image is not uploaded (original_image is None)")
else:
    show_image("Original Image", original_image)

# Convert to grayscale
gray = cv2.cvtColor(original_image, cv2.COLOR_BGRA2GRAY)
show_image("Grayscale Image", gray)

# Convert the previous image in grayscale (gray) in a tensor called gray_tensor
gray_tensor = torch.tensor(gray, dtype=torch.float32) / 255.0
show_image("Grayscale Image as tensor", gray_tensor)

# Check that, after executing this block of code, the message Image read!!! is
# printed below.
if original_image is not None:
    print("Image read!!!!")
    show_image("Original Image", original_image)
else:
    show_image("Image read failed!", original_image)

#Plot the original image and in grayscale
original_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
gray_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
fig, ax = plt.subplots(1,2,figsize=(8,6))
ax[0].imshow(original_rgb)
ax[0].set_title('Original Image')
ax[0].axis('off')
ax[1].imshow(gray_rgb, cmap='gray')
ax[1].set_title('Grayscale Image')
ax[1].axis('off')

# Compute and display the shape of the grayscale image
print("Grayscale Image Shape:", gray.shape)

# Compute and display the resolution and aspect ratio of the image
height, width = original_image.shape [:2]
resolution = height * width
aspect_ratio = width / height
print(f"Resolution: {resolution} pixels")
print(f"Aspect Ratio: {aspect_ratio:.2f}")

#Generate the histogram of the previous image and display it
# Compute histogram using NumPy
hist_np, bins = np.histogram(gray.flatten(), bins=256, range=[0,256])
plt.figure(figsize=(8,6))
plt.plot(hist_np, color='blue')
plt.title("Histogram using NumPy")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")

# Compute histogram using PyTorch (fixed method to match NumPy)
hist_torch = torch.histc(gray_tensor * 255, bins=256, min=0, max=255)
plt.figure(figsize=(8,6))
plt.plot(hist_torch.numpy(), color='black')
plt.title("Histogram using PyTorch")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()

#Histogram operations

# Histogram Equalization. Compute it and show both grayscale and equalized images
hist_eq = cv2.equalizeHist(gray)
show_image("Grayscale Image", gray)
show_image("Histogram Equalized Image", hist_eq)

# Histogram Negative Transformation
negative = 255 - gray
show_image("Negative Image", negative)

# Compute the Histogram Negative using the  equivalent in Torch (equivalent)
negative_torch = 1.0 - gray_tensor
show_image("Negative Image (Torch)", negative_torch.numpy())

# Binarization using a threshold of 130
_, binary = cv2.threshold(gray, 130, 255, cv2.THRESH_BINARY)
show_image("Binarized Image (Threshold = 130)", binary)

# Binarize the gray_tensor using Torch (equivalent)
binary_torch = (gray_tensor > 130/255.0).float()
show_image("Binarized Image (Torch)", binary_torch.numpy())

#Arithmetic Operations

# Add to all the pixels in "gray" image the value of intensity 50
brighter = cv2.add(50, gray)  # Increase brightness
show_image("Grayscale Image", gray)
show_image("Brighter Image (+50)", brighter)

# Torch equivalent
brighter_torch = torch.clamp(gray_tensor * 255 + 50, 0, 255)
show_image("Brighter Image (Torch, +50)", brighter_torch.numpy())

# Subtract to all the pixels in "gray" image the value of intensity 50
darker = cv2.subtract(gray, 50)  # Decrease brightness
show_image("Grayscale Image", gray)
show_image("Darker Image (-50)", darker)

# Increase all the pixels in "gray" image a 50%
contrast = cv2.multiply(gray, 1.5)  # Increase contrast
show_image("Grayscale Image", gray)
show_image("Higher Contrast Image (x1.5)", contrast)

# Logical Operations

# Additional preprocessing techniques
#In future laboratory sessions we will be seeing other techniques that can be used for preprocessing, like filtering, edge detection, deblurring... we will end this laboratory session learning one possible approach just for resize images.

# Read the image provided in the laboratory session as grayscale
fish_image = cv2.imread("Lab02_Fish_under_water.jpg", cv2.IMREAD_GRAYSCALE)
# Binarized the image using a threshold of 128
_, fish_binary = cv2.threshold(fish_image, 128, 255, cv2.THRESH_BINARY)
show_image("Binarized Fish Image", fish_binary)

# Invert the image before detecting and removing small isolated objects
fish_binary = cv2.bitwise_not(fish_binary)
show_image("Inverted Binarized Fish Image", fish_binary)

# Detect and remove small isolated objects while preserving grouped ones
num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fish_binary, connectivity=8)
filtered_image = np.zeros_like(fish_binary)
min_size = 10000  # Adjusted threshold to remove only small isolated objects
for i in range(1, num_labels):
    if stats[i, cv2.CC_STAT_AREA] > min_size:
        filtered_image[labels == i] = 255

show_image("Filtered Binary Image", filtered_image)

# Apply AND operation between the binary image and the one we just filtered
and_result = cv2.bitwise_and(fish_binary, filtered_image)
show_image("AND Operation on Filtered Binary Images", and_result)

# Apply OR operation between the binary image and the one we just filtered
or_result = cv2.bitwise_or(fish_binary, filtered_image)
show_image("OR Operation on Filtered Binary Images", or_result)

# Apply XOR operation between the binary image and the one we just filtered
xor_result = cv2.bitwise_xor(fish_binary, filtered_image)
show_image("XOR Operation on Filtered Binary Images", xor_result)

# Can you try to count how many fishes are in the XOR_result image???
fish_size = 200
num_labels_xor, _, stats_xor, _ = cv2.connectedComponentsWithStats(xor_result, connectivity=8)
num_fish_xor = np.sum(stats_xor[1:, cv2.CC_STAT_AREA] > fish_size)
print(f"Number of detected fish in XOR result: {num_fish_xor}")

# Morphological operations
#In this piece of code you are going to test how you can apply dilation and erosion operations explained in the lectures with OpenCV library

# Morphological Operations.
# Create a squared Kernel of 5x5
kernel = np.ones((5,5), np.uint8)

# Apply dilation to the filtered_image using the kernel, once
dilated = cv2.dilate(filtered_image, kernel, iterations=1)
show_image("Dilated Image", dilated)

# Apply erosion to the filtered_image using the kernel, TWICE
eroded = cv2.erode(filtered_image, kernel, iterations=2)
show_image("Eroded Image", eroded)

# Apply opening to the filtered_image using the kernel
opened = cv2.morphologyEx(filtered_image, cv2.MORPH_OPEN, kernel)
show_image("Opened Image", opened)

# Apply closing to the filtered_image using the kernel
closed = cv2.morphologyEx(filtered_image, cv2.MORPH_CLOSE, kernel)
show_image("Closed Image", closed)