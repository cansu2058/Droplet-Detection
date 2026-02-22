import torch
import numpy as np
import matplotlib.pyplot as plt
import cv2
import urllib.request

from PIL.ImageOps import grayscale
from setuptools.command.rotate import rotate
from sympy import rotations
# Import transformations from torchvision to preprocess images (e.g., resizing, normalization, augmentation).
from torchvision import transforms

# Import datasets from torchvision, which provides common datasets like CIFAR-10.
import datasets
from sympy.utilities.lambdify import TORCH_TRANSLATIONS

# Import DataLoader for batching and random_split for splitting datasets into training, validation, and test sets.
from torch.utils.data import DataLoader, random_split

# Import from PIL (Pillow) a function to handle image conversions between OpenCV and TorchVision.
from PIL import Image
from torchvision.datasets import CIFAR10
from torchvision.transforms.v2.functional import horizontal_flip, vertical_flip, resized_crop, affine, perspective

#Auxiliary functions to display images we will be obtaining

# Function to display images
def show_image(title, img):
    plt.figure(figsize=(6,6))
    if isinstance(img, torch.Tensor):
        img = img.permute(1, 2, 0).numpy()
    if isinstance(img, np.ndarray) and img.shape[-1] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    plt.imshow(img, cmap = plt.cm.Spectral) # <= This avoids blue images :)
    plt.title(title)
    plt.axis('off')
    plt.show()

# Function to display multiple augmented images
def show_augmented_images(title, images):
    fig, axes = plt.subplots(1, len(images), figsize=(15, 5))
    for i, img in enumerate(images):
        img = img.permute(1, 2, 0).numpy()
        axes[i].imshow(img)
        axes[i].axis('off')
    plt.suptitle(title)
    plt.show()

#Load an image from an URL and resize it to **64x128**

# Load the original image from URL
url = "https://lumiere-a.akamaihd.net/v1/images/image_220cf15f.jpeg?region=0%2C0%2C540%2C810"
resp = urllib.request.urlopen(url)
image_array = np.asarray(bytearray(resp.read()), dtype=np.uint8)
original_image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
pil_image = Image.fromarray(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
show_image("Original Image", original_image)

# 1. Resizing: resize image to 64x128 using the appropriate method from Torch transforms
resize_transform = transforms.Resize((64, 128))
resized_image = resize_transform(pil_image)
show_image("Resized Image", resized_image)

#Data augmentation. Use the dictionary to apply the data augmentation techniques indicated by the dictionary key. Remember to use the corresponding library from TorchVision

# Data Augmentation (Applying one transformation at a time)
# Apply the transformations indicated by the dictionary key and using the method from Torch transforms
augmentations = {
    "Horizontal Flip": transforms.RandomHorizontalFlip(p=1),
    "Vertical Flip": transforms.RandomVerticalFlip(p=1),
    "Rotation 30°": transforms.RandomRotation(30),
    "Resized Crop": transforms.RandomResizedCrop(32, scale=(0.8, 1.0)),
    "Color Jitter": transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.2),
    "Affine Transform": transforms.RandomAffine(degrees=20, translate=(0.2, 0.2), scale=(0.8, 1.2)),
    "Perspective Distortion": transforms.RandomPerspective(distortion_scale=0.5, p=1.0)
}
#Show augmented images one by one
for name, transform in augmentations.items():
    transformed_image = transform(pil_image)
    if isinstance(transformed_image, torch.Tensor):
        transformed_image = transforms.ToPILImage()(transformed_image)
    show_image(name, transformed_image)

#**Batching**: Even if it is a parameter inside the modules of Keras or Torch we usually do not need to handle, recreate the following code to learn about the DataLoader and the difference with NumPy
# 4. Batching (Loading and splitting dataset)
# Load the CIFAR-10 dataset from the Torch datasets function,
# converting images to tensors (use transform.ToTensor)
# and downloading it if not already available.
dataset = CIFAR10(
    root='./data',
    train=True,
    download=True,
    transform=transforms.ToTensor()
)
# Define dataset sizes for training, validation, and testing
train_size = int(0.8*len(dataset))  # 80% of data for training
val_size = int(0.1*len(dataset))    # 10% of data for validation
test_size = len(dataset)-train_size-val_size  # Remaining 10% for testing

# Split the dataset into training, validation, and testing sets
train_set, val_set, test_set = random_split(dataset, [train_size, val_size, test_size])

# Use PyTorch DataLoader to prepare dataset for batch processing (size 64)
# Use shuffle=True to ensure training data is randomized each epoch
train_loader = DataLoader(dataset=train_set, batch_size=64, shuffle=True)

# In val/test, use shuffle=False to keeps validation and test sets in fixed order
val_loader = DataLoader(dataset=val_set, batch_size=64, shuffle=False)
test_loader = DataLoader(dataset=test_set, batch_size=64, shuffle=False)

# Batching using NumPy (Alternative Approach)
# Convert training dataset into a NumPy array of image tensors
train_np = np.array([data[0].numpy() for data in train_set])

# Calculate the number of batches (each batch has 64 samples)
n_batches = len(train_np) // 64

# Split dataset into batches manually using NumPy
numpy_batches = np.array_split(train_np, n_batches)

# Display number of batches created by PyTorch DataLoader and NumPy splitting
print(f"Total training batches (PyTorch DataLoader): {len(train_loader)}")
print(f"Total training batches (NumPy split): {len(numpy_batches)}")

#Plot the original image and in grayscale
grayscale_transform = transforms.Grayscale(num_output_channels=1)
grayscale_image = grayscale_transform(pil_image)
#Display Original
show_image("Original Image", pil_image)
#Display Grayscale
plt.figure(figsize=(6,6))
plt.imshow(grayscale_image, cmap='gray')
plt.title("Grayscale Image")
plt.axis('off')
plt.show()