# CT Scan Valve Detection - Data Preparation 
## Work Instructions
### Overview
This notebook processes CT scan DICOM files to create a labeled dataset for valve detection using YOLO format annotations.

## Requirements
#### 1. Environment Setup
**Install required packages**
pip install -r requirements.txt

#### 2. Required Directory Structure
```
project/
├── data/
    ├── raw/              # Place DICOM files here
        └── DICOM/ 
    ├── processed/        # Output will be saved here
           └── yolo_annotations 
├──main.ipynb        # This notebook
├── dicom_read.py
├── label_segmentation.py
├── dataset_preparation.py
├── requirements.txt
```

**Create data folder**
1. `data` folder, the main data directory inside `ct_labeling`. 

**Create the following subfolders inside `data`**
1. raw → DICOM - Contains DICOM files (`ct_labeling/data/raw/DICOM/`)
2. processed → yolo_annotations - Contains output CSV files (`ct_labeling/data/processed/yolo_annotations/`)

#### 3. Input Data Requirements
- DICOM files 
- Files should contain CT scan slices

## Instructions

#### STEP 1: Import Libraries and Initialize
**What it does:** Loads all required modules and sets up the environment
```python
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

import dicom_read
import label_segmentation as seg
import dataset_preparvation
```
**Expected output:** No errors, all imports successful
**Troubleshooting:**  If import errors occur, verify all `.py` files are in the correct location and check that all packages are installed by running `pip install -r requirements.txt`

---

#### STEP 2: New data frame
**What it does:** Creates new empty DataFrames for storing pixel and bounding box data
```python
scan_bbox_df,scan_pixel_df = dicom_read.new_df(True)
```
**Parameters:**
- `True` → Creates empty DataFrames (use for new processing session)
- `False` → Preserves existing DataFrames (use when continuing work)

**When to use `True`:**
- First time running the notebook in a session
- Starting a brand new scan (depend on you)
- After saving data (Step 10) and moving to next scan

**When to use `False`:**
- Adding more slices to the current scan
- Continuing work on the same scan after running Steps 7-9

**⚠️** If you run `new_df(True)` after processing slices but **before saving** (Step 10), **all your work will be permanently lost!**

**Workflow:**
1. **Start of new scan:** `new_df(True)` → Creates empty DataFrames
2. **Process slices:** change `new_df(True)` → `new_df(False)` while annotating multiple slices (Steps 7-9)
3. **Save data:** Run Step 10 to save to CSV
4. **Next scan:** Change back to `new_df(True)` → Resets for new scan

**Expected output:** 
```
Reading from: data/raw
Saving to: data/processed
```
---
#### STEP 3: Load yolo_annotations Files
**What it does:** Loads previously saved annotations if they exist
**Action required:**  Update the path to your processed data folder `excel_file` 
```python
    excel_file = '/path to your relevant folder/data/processed/yolo_annotations'
    df_pixels, pixels_images_lst, df_bbox_data = dataset_preparation.read_csv_to_df(excel_file) 
```
**Expected output:**
If files exist:
```
Reading data from CSV files in: /Users/yourname/ct_labeling/data/processed/yolo_annotations
Loaded 196 bounding boxes and 196 image slices
```
If files don't exist:
```
FileNotFoundError: [Errno 2] No such file or directory: '/Users/.../yolo_annotations/pixels.csv'
```
**Troubleshooting:** 
-  First run: If no files found, this is normal - files will be created in Step 10
- Ensure the directory `/data/processed/yolo_annotations/` exists
---

#### STEP 4: Check if Scan Already Processed
**What it does:** Verifies whether the current scan has already been labeled to avoid duplicate work

**Action required:** Update `series_path` to the current DICOM scan folder
```python
series_path = '/path_to_your_relevant_folder/data/raw/DICOM/11'
labeled = dicom_read.is_scan_already_labeled(Path(series_path),df_bbox_data['path'])
```
**Expected output:**
If already processed: 
```
This scan has already been labeled, move to the next scan
```
If not proceesesd:
```
Move on and process this scan :)
```

**Note:** If Step 3 failed (no existing CSV), skip this step and proceed to Step 5

---

#### STEP 5: Process DICOM Files
**What it does:** Reads DICOM files, selects the best series, and prepares images for annotation

```python
series_path = dicom_read.readscan(series_path)
df_series = dicom_read.select_relevant_series(series_path)
chosen, chosen_path = dicom_read.choose_best_series(df_series)
images, dicom = dicom_read.read_images(str(chosen_path)) 
exposure_images, original_images = seg.prepare_images_to_crop(images,dicom,(150, 255))
```

**Expected output:**
```
✓ Scan reading complete
Relevant_series: ...
Best series: ...
✓ Finished reading images and DICOM files
✓ Images have been processed
```
**Troubleshooting:** 
- No relevant series found: this scan doesn't contain suitable data → **skip** to next scan
- Path error: Verify `series_path` points to correct DICOM folder

---

#### STEP 6: Process Non-Valve Slices
**What it does:** Identifies and saves slices that don't contain the valve
⚠️ Complete Step 7 first to identify valve location, then return here

**Action required:** 
After completing Step 7, update these indices:
- `not_valve_idx_1`: Last slice index **before** valve appears
- `not_valve_idx_2`: First slice index **after** valve disappears

```python
not_valve_idx_1 = 85 #the last index before the valve appears
not_valve_idx_2 = 117 #the first index after the valve disappears
scan_pixel_not_df, scan_bbox_not_df = dataset_preparation.process_non_valve_slices(not_valve_idx_1,not_valve_idx_2,exposure_images,chosen_path,dicom)
```
**Expected output:**
```
scan_pixel_not_df, scan_bbox_not_df dataframe 
DataFrames created with shape: (262144, X) and (X, 6)
```

**How to find indices:**
1. Run Step 7 to visualize slices
2. Scroll through images to find where valve starts and ends
3. Note the slice numbers
4. Return here and update the indices
---

#### STEP 7: Detect Valve and Create Bounding Box
**What it does:** Displays slices and allows you to manually define the bounding box around the valve
**Action required:** Adjust parameters until the bounding box tightly fits around the valve
```python
image_idx = 100

y_top = 260
y_bottom = 299
x_left =204
x_right = 255

ValveRegion = seg.ValveRegion(y_top,y_bottom,x_left,x_right)
seg.plot_for_crop(exposure_images, image_idx, ValveRegion)
```
**Expected output:** 
```
Slice: 101 / 228
Current crop: y[260:299], x[204:255]
Adjust boundaries until the valve is centered and fills most of the cropped region.
Start with a wide crop, then gradually tighten until you find the optimal size.

Plot 3 images:
1. Full slice
2. Cropped valve region
3. Full slice with bounding box overlay
```
**Instructions:**
1. **Find valve location:**
   - Change `image_idx` to scroll through slices (0 to total_slices)
   - Identify slices where valve is visible
   
2. **Adjust bounding box:**
   - Modify `y_top`, `y_bottom`, `x_left`, `x_right` values
   - Goal: Box should tightly surround valve with minimal extra space
   - Re-run cell after each adjustment to see results

3. **Optimize fit:**
   - Start with a large box, then gradually shrink
   - Valve should fill 70-90% of cropped region
   - Keep some margin to account for valve movement between slices

**Troubleshooting:**
- Poor contrast: Return to Step 5 and adjust the threshold values `(150, 255)` in the last line: 
    - Lower first value (e.g., `130`) for darker images
    - Raise second value (e.g., `270`) for brighter images
- Can't see valve: Try different `image_idx` values
- Valve too small/large: Adjust box coordinates incrementally (±5-10 pixels)
---

#### STEP 8: Create DataFrames for Current Slice
**What it does:** Converts the current slice and its bounding box into DataFrame format
⚠️ Verify parameters before running
- `class_id=1` for valve slices
- `has_valve=True` for valve slices
- `image_idx` matches the slice you just annotated in Step 7

```python
bbox_data = dataset_preparation.labeling_to_df(chosen_path, ValveRegion, dicom[image_idx], class_id=1, has_valve=True)
pixels = dataset_preparation.pixels_to_df(exposure_images[image_idx])
```
**Expected output:**
```
bbox_data: (1, 6) DataFrame
pixels: (262144, 1) DataFrame
```
---

#### STEP 9: Combine DataFrames
**What it does:** Appends the current slice data to the DataFrames
```python
scan_bbox_df = pd.concat([scan_bbox_df, bbox_data], ignore_index=True)
scan_pixel_df = pd.concat([scan_pixel_df, pixels], axis=1)
```
**Note**: Repeat Steps 7-9 for each valve-containing slice in the scan

---

#### STEP 10: Save Data to CSV
**What it does:** Saves all processed data to CSV files

**Action required:** Update `excel_file` path (same file as Step 3)

```python
excel_file = '/path to your relevant folder/data/processed/yolo_annotations'
dataset_preparation.write_data_to_csv(excel_file,scan_pixel_not_df,scan_bbox_not_df)
dataset_preparation.write_data_to_csv(excel_file,scan_pixel_df,scan_bbox_df)
```

**Expected output:**
```
Successfully saved data to `excel_file` 
```
---

#### STEP 11: Verify Saved Data
**What it does:** Loads saved data and displays a sample slice to confirm integrity
**Action required:**
- Update `excel_file` path
- Change `index` to view different slices 
```python
df_pixels, pixels_images_lst, df_bbox_data = dataset_preparation.read_csv_to_df(excel_file)

plt.imshow(pixels_images_lst[index], cmap='gray') 
```

**Expected output:**
```
Reading data from CSV files in:
Loaded 196 bounding boxes and 196 image slices

Grayscale image of the selected slice
```
---
## Output Files
After successful completion, you should have:
```
data/processed/
├── pixels.csv       # Image pixel data (262144 rows × N columns)
└── bbox_data.csv    # YOLO format annotations (N rows × 6 columns)
```

### Column descriptions:
**pixels.csv**: 
- Each column represents one flattened image (512×512 = 262,144 pixels)
- Column names are sequential integers (0, 1, 2, ...)
- Values are normalized pixel intensities

**bbox_data.csv**: 
- `path`: Path to original DICOM series
- `created_date`: Date annotation was created
- `StudyInstanceUID`: Unique study identifier (for tracing scans)
- `class_id`: 0 (no valve) or 1 (has valve)
- `ValveRegion`: Bounding box coordinates (y_top, y_bottom, x_left, x_right)
- `yolo_label`: Normalized YOLO format (x_center, y_center, width, height)
---

### Troubleshooting

| Issue | Possible Cause | Solution |
|-------|----------------|----------|
| No DICOM files found | Incorrect path | Verify `series_path` in Step 4 |
| Import errors | Missing packages | Run `pip install -r requirements.txt` |
| No relevant series | Incompatible scan type | Skip to next scan |
| Poor image contrast | Wrong threshold | Adjust `(150, 255)` in Step 5 |
| Valve not visible | Wrong slice index | Try different `image_idx` in Step 7 |
| Bounding box misaligned | Incorrect coordinates | Adjust y_top, y_bottom, x_left, x_right in Step 7 |
| Data lost after rerun | Used `new_df(True)` | Always save (Step 10) before setting to True |
| FileNotFoundError in Step 3 | First run | Normal - files created in Step 10 |

---

### Tips
#### For Each New Scan:
1. Run Step 2 with `new_df(True)` to reset
2. Run Step 4 to check if already processed
3. Process all valve slices (Steps 7-9)
4. Process non-valve slices (Step 6)
5. Save data (Step 10)
6. Verify (Step 11)

#### For Multiple Slices in Same Scan:
1. Keep `new_df(False)` after first slice
2. Repeat Steps 7-9 for each valve slice
3. Save once at the end (Step 10)

#### Recommended:
- Save frequently (after every 10-15 slices) as you wish and remember to change to `True`
- Document valve index ranges for each scan
- Keep track of processed scans in a separate log
- Review random samples periodically (Step 11)

## Contact

**Author:** Maya Sharon  
**mail:** Mayasharon@mail.tau.ac.il