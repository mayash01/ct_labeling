# CT Scan Valve Detection - Data Preparation Pipeline
## Work Instructions

### Overview
This notebook processes CT scan DICOM files to create a labeled dataset for valve detection using YOLO format annotations.

---

## Prerequisites

### 1. Environment Setup
**Before running this notebook:**

# Install required packages
pip install -r requirements.txt


### 2. Required Directory Structure
```
project/
├── data/
│   ├── raw/              # Place DICOM files here
│   ├── processed/        # Output will be saved here
│   └── dataset/          # later for the model 
├── notebooks/
│   └── main.ipynb        # This notebook
└── src/
    ├── dicom_read.py
    ├── label_segmentation.py
    └── dataset_preparation.py
```

### 3. Input Data Requirements
- DICOM files (.dcm format)
- Files should contain CT scan images with valve structures
- Minimum image dimensions: 512x512 pixels

---

## Step-by-Step Instructions

### STEP 1: Import Libraries and Initialize
**What it does:** Loads all required modules and sets up the environment
```python
# Cell 1
import dicom_read
import label_segmentation as seg
import dataset_preparation
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Set display options
pd.set_option('display.max_columns', None)
%matplotlib inline
```

**Expected output:** No errors, all imports successful

**Troubleshooting:** If import errors occur, verify all .py files are in the correct location

---

### STEP 2: Configure Paths
**What it does:** Sets up input/output directories
```python
# Cell 2
# MODIFY THESE PATHS FOR YOUR DATA
raw_data_dir = Path("data/raw")
output_dir = Path("data/processed")
output_file = output_dir / "yolo_annotations"  # .parquet or .csv will be added

# Create output directory if it doesn't exist
output_dir.mkdir(parents=True, exist_ok=True)

print(f"Reading from: {raw_data_dir}")
print(f"Saving to: {output_dir}")
```

**Action required:** Update `raw_data_dir` to point to your DICOM files

**Expected output:** 
```
Reading from: data/raw
Saving to: data/processed
```

---

### STEP 3: Load DICOM Files
**What it does:** Reads CT scan DICOM files and extracts metadata
```python
# Cell 3
# Load DICOM files
dicom_files = list(raw_data_dir.glob("*.dcm"))
print(f"Found {len(dicom_files)} DICOM files")

# Read first file as example
if dicom_files:
    sample_dicom = dicom_read.read_dicom(dicom_files[0])
    print(f"Sample image shape: {sample_dicom.pixel_array.shape}")
else:
    print("WARNING: No DICOM files found!")
```

**Expected output:**
```
Found 50 DICOM files
Sample image shape: (512, 512)
```

**Troubleshooting:** 
- If no files found, check `raw_data_dir` path
- If shape error, verify DICOM files are valid CT scans

---

### STEP 4: Process Exposure Images
**What it does:** Extracts and processes image slices from DICOM series
```python
# Cell 4
# Process all DICOM files
exposure_images = []

for dicom_file in dicom_files:
    dicom_data = dicom_read.read_dicom(dicom_file)
    pixel_array = dicom_data.pixel_array
    
    # Normalize to 0-255 range
    normalized_img = seg.normalize_image(pixel_array)
    exposure_images.append(normalized_img)

print(f"Processed {len(exposure_images)} images")
print(f"Image shape: {exposure_images[0].shape}")
```

**Expected output:**
```
Processed 50 images
Image shape: (512, 512)
```

---

### STEP 5: Valve Detection and Segmentation
**What it does:** Identifies valve regions using segmentation algorithms
```python
# Cell 5
# Parameters for valve detection (ADJUST AS NEEDED)
valve_threshold = 0.5  # Threshold for valve detection
min_valve_area = 100   # Minimum area in pixels

# Detect valves
valve_indices = []
valve_regions = []

for idx, img in enumerate(exposure_images):
    # Apply segmentation
    valve_mask = seg.detect_valve(img, threshold=valve_threshold)
    
    # Check if valve found
    if seg.has_valve(valve_mask, min_area=min_valve_area):
        valve_indices.append(idx)
        valve_regions.append(valve_mask)

print(f"Found valves in {len(valve_indices)} out of {len(exposure_images)} images")
```

**Action required:** Adjust `valve_threshold` and `min_valve_area` based on your data

**Expected output:**
```
Found valves in 20 out of 50 images
```

---

### STEP 6: Visualize Results (QA Check)
**What it does:** Displays sample images with detected valves for quality control
```python
# Cell 6
# Visualize first 5 valve detections
fig, axes = plt.subplots(2, 5, figsize=(20, 8))

for i in range(min(5, len(valve_indices))):
    idx = valve_indices[i]
    
    # Original image
    axes[0, i].imshow(exposure_images[idx], cmap='gray')
    axes[0, i].set_title(f'Image {idx}')
    axes[0, i].axis('off')
    
    # Valve mask
    axes[1, i].imshow(valve_regions[i], cmap='jet', alpha=0.5)
    axes[1, i].set_title(f'Valve Mask {idx}')
    axes[1, i].axis('off')

plt.tight_layout()
plt.show()
```

**Action required:** Visually inspect results. If valves are not detected correctly, return to Step 5 and adjust parameters

**Expected output:** 10 images showing original scans and valve masks

---

### STEP 7: Separate Valve and Non-Valve Images
**What it does:** Splits images into two categories for balanced dataset
```python
# Cell 7
# Define indices for images without valves
# EXAMPLE: Assume valves are in middle section
not_valve_idx_1 = 10  # Images before this index have no valve
not_valve_idx_2 = 40  # Images after this index have no valve

# Split images
not_valve_images = list(chain(
    exposure_images[0:not_valve_idx_1],
    exposure_images[not_valve_idx_2:-1]
))

valve_images = exposure_images[not_valve_idx_1:not_valve_idx_2]

print(f"Valve images: {len(valve_images)}")
print(f"Non-valve images: {len(not_valve_images)}")
```

**Action required:** Update `not_valve_idx_1` and `not_valve_idx_2` based on your data

---

### STEP 8: Create DataFrame for Pixels and Labels
**What it does:** Converts images and labels to DataFrame format
```python
# Cell 8
# Initialize DataFrames
scan_pixel_valve_df = pd.DataFrame()
scan_bbox_valve_df = pd.DataFrame()
scan_pixel_not_df = pd.DataFrame()
scan_bbox_not_df = pd.DataFrame()

# Process valve images
for im in valve_images:
    pixels = dataset_preparation.pixels_to_df(im)
    scan_pixel_valve_df = pd.concat([scan_pixel_valve_df, pixels], axis=1)
    
    bbox_data = dataset_preparation.labeling_to_df(
        image_path=str(raw_data_dir),
        valve_region=valve_mask,  # From segmentation
        dicom_metadata=sample_dicom,
        class_id=1,
        has_valve=True
    )
    scan_bbox_valve_df = pd.concat([scan_bbox_valve_df, bbox_data])

# Process non-valve images
for im in not_valve_images:
    pixels = dataset_preparation.pixels_to_df(im)
    scan_pixel_not_df = pd.concat([scan_pixel_not_df, pixels], axis=1)
    
    bbox_data = dataset_preparation.labeling_to_df(
        image_path=str(raw_data_dir),
        valve_region=None,
        dicom_metadata=sample_dicom,
        class_id=0,
        has_valve=False
    )
    scan_bbox_not_df = pd.concat([scan_bbox_not_df, bbox_data])

print(f"Pixel DataFrame shape: {scan_pixel_valve_df.shape}")
print(f"BBox DataFrame shape: {scan_bbox_valve_df.shape}")
```

**Expected output:**
```
Pixel DataFrame shape: (262144, 30)
BBox DataFrame shape: (30, 6)
```

---

### STEP 9: Combine and Save Data
**What it does:** Merges all data and saves to disk
```python
# Cell 9
# Combine valve and non-valve data
combined_pixels = pd.concat([scan_pixel_valve_df, scan_pixel_not_df], axis=1)
combined_bbox = pd.concat([scan_bbox_valve_df, scan_bbox_not_df], ignore_index=True)

# Reset column names for pixels
combined_pixels.columns = range(len(combined_pixels.columns))

print(f"Final pixel data: {combined_pixels.shape}")
print(f"Final bbox data: {combined_bbox.shape}")

# Save to Parquet (recommended) or CSV
dataset_preparation.write_data_to_parquet(
    data_dir=output_dir,
    pixels_data=combined_pixels,
    bbox_data=combined_bbox
)

print(f"✓ Data saved successfully to {output_dir}")
```

**Expected output:**
```
Final pixel data: (262144, 50)
Final bbox data: (50, 6)
Successfully saved data to data/processed
```

---

### STEP 10: Verify Saved Data
**What it does:** Loads saved data to verify integrity
```python
# Cell 10
# Load and verify
df_pixels, images_list, df_bbox = dataset_preparation.read_parquet_to_df(output_dir)

print(f"Loaded {len(images_list)} images")
print(f"Loaded {len(df_bbox)} bounding boxes")
print(f"Sample bbox data:")
print(df_bbox.head())

# Visualize one reconstructed image
plt.figure(figsize=(8, 8))
plt.imshow(images_list[0], cmap='gray')
plt.title('Reconstructed Image from Saved Data')
plt.axis('off')
plt.show()
```

**Expected output:**
```
Loaded 50 images
Loaded 50 bounding boxes
Sample bbox data:
[DataFrame preview]
```

---

## Output Files

After successful completion, you should have:
```
data/processed/
├── pixels.parquet       # Image pixel data (262144 rows × N columns)
└── bbox_data.parquet    # YOLO format annotations (N rows × 6 columns)
```

**Column descriptions:**
- **pixels.parquet**: Each column represents one flattened image (512×512 = 262,144 pixels)
- **bbox_data.parquet**: 
  - `image_path`: Path to original DICOM
  - `class_id`: 0 (no valve) or 1 (valve)
  - `x_center`, `y_center`: Normalized bounding box center
  - `width`, `height`: Normalized bounding box dimensions

---

## Quality Checks

Before proceeding to model training:

- [ ] All images loaded successfully (no errors in Step 3)
- [ ] Valve detection looks correct (Step 6 visualization)
- [ ] Balanced dataset (similar number of valve/non-valve images)
- [ ] Bounding boxes are reasonable (0 < values < 1)
- [ ] Data can be reloaded successfully (Step 10)

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| No DICOM files found | Check `raw_data_dir` path |
| Import errors | Run `pip install -r requirements.txt` |
| Memory error | Process images in batches |
| Valve not detected | Adjust `valve_threshold` in Step 5 |
| Wrong bounding boxes | Check segmentation masks in Step 6 |

---

## Next Steps

After successful data preparation:

1. Split data into train/validation/test sets
2. Train YOLO model using prepared annotations
3. Evaluate model performance
4. Deploy for inference

---

## Notes

- **Processing time:** ~5-10 minutes for 50 images
- **Memory requirement:** ~2GB RAM minimum
- **Recommended:** Run cells sequentially, don't skip steps