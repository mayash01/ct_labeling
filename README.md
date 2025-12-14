# CT_labeling
Processes cardiac CT scan from DICOM files to create a labeled dataset

## Overview
This project processes DICOM files from cardiac CT scans to detect and label valve structures, generating training data for machine learning models. The pipeline extracts image slices, identifies valve regions, and creates YOLO-format annotations suitable for object detection tasks.

### Setup
**Install dependencies:**
pip install -r requirements.txt

**Create data directories:**
```python
from pathlib import Path

Path("data/raw/DICOM").mkdir(parents=True, exist_ok=True)
Path("data/processed/yolo_annotations").mkdir(parents=True, exist_ok=True)
Path("data/dataset").mkdir(parents=True, exist_ok=True)
```

## Project Structure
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

## Quick Start
1. **Place DICOM files** in `data/raw/DICOM/` organized by scan (e.g., `DICOM/11/`, `DICOM/12/`)
2. **Open the notebook:**
```
jupyter notebook main.ipynb
```
3. **Follow the step-by-step workflow** - see [Work Instructions (WI.md)](WI.md) for detailed guidance
4. **Process scans** to generate annotated data in `data/processed/yolo_annotations/`



### Documentation
- **[WI.md](WI.md)** - Comprehensive step-by-step work instructions
- **[requirements.txt](requirements.txt)** - Python package dependencies

### Contact
**Author:** Maya Sharon  
**mail:** Mayasharon@mail.tau.ac.il

*Last updated: 14/12/2025*
