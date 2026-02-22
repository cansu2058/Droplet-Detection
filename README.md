Problem Statement
The goal is to detect droplets on boar sperm tails, using classical preprocessing. 
This task was challenging because there were lots of sperm heads that share similar 
intensity with droplets which are often located near complex tail structures. 
The only difference between the heads and droplets is their size. 
The final output is a visualization where detected droplets are highlighted in red 
on the original image. The result is achieved by using classical preprocessing and 
an area based filter to subtract the larger sperm heads from the binary mask.

Proposed Pipeline
Input
Grayscale Conversation
Contrast Enhancement
Noise Reduction
Binarization
Size Based Feature Extraction
Heads Mask Generation
Droplet Isolation
Final Output

How to run:
1. Download the image Image_00015 and place it in a known directory.
2. Update the image_path variable in the script to match the location on your computer.
3. Open a terminal or IDE (like PyCharm) and execute the script.
4. The script will display a series of windows showing the intermediate steps and finally the result with red highlights.
