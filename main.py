import pandas as pd
import cv2
import matplotlib.pyplot as plt
import os
import numpy as np

# --------------------------
# 1️⃣ Load CSV
# --------------------------
csv_file = "Meta traffic dataset.csv"
df = pd.read_csv(csv_file)

# --------------------------
# 2️⃣ ClassId → Sign Name Mapping
# --------------------------
class_names = {
    0: "Speed limit 20", 1: "Speed limit 30", 20: "Speed limit 50", 30: "Speed limit 60",
    40: "Speed limit 70", 43: "Speed limit 80", 44: "End of speed restriction 80 km/h",
    45: "Speed limit 100", 46: "Speed limit 120",
    11: "Cross roads ahead", 18: "Danger place", 19: "Bend left", 20: "Bend right",
    21: "Zigzag road", 22: "Hump or rough road", 23: "Slippery road", 24: "Narrow road",
    25: "Man at work", 31: "Wild animals ahead",
    10: "No overtaking", 17: "No entry", 32: "End of overtaking prohibition",
    15: "Mandatory instruction ahead", 16: "Lorries only", 33: "Compulsory right turn",
    34: "Compulsory left turn", 35: "Compulsory ahead only", 36: "Compulsory ahead or right turn",
    37: "Compulsory left turn", 38: "Compulsory keep right", 39: "Compulsory keep left",
    12: "Priority road", 13: "Give way", 14: "Stop", 41: "Roundabout",
    27: "Pedestrian cross", 28: "School ahead", 29: "Cycling zone",
    26: "Single ahead or medium speed", 47: "Two-way road"
}

df['Sign_Name'] = df['ClassId'].apply(lambda x: class_names.get(x, "Unknown"))

# --------------------------
# 3️⃣ Display images with text on the right
# --------------------------
base_folder = "C:/Users/tamil/OneDrive/Desktop/traffic sign/Meta"

for idx, row in df.iterrows():
    img_path = os.path.join(base_folder, os.path.basename(row["Path"]))
    sign_name = row["Sign_Name"]

    img = cv2.imread(img_path)
    if img is None:
        print(f"❌ Cannot read image: {img_path}")
        continue

    # Resize for neat display
    img = cv2.resize(img, (128, 128))
    
    # Create a blank area for text on the right
    text_area = np.ones((128, 200, 3), dtype=np.uint8) * 255  # white background
    cv2.putText(text_area, sign_name, (5, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2, cv2.LINE_AA)

    # Concatenate image + text area horizontally
    combined = np.hstack((img, text_area))

    # Convert BGR → RGB for Matplotlib
    combined_rgb = cv2.cvtColor(combined, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(6,3))
    plt.imshow(combined_rgb)
    plt.axis("off")
    plt.show()
