# ct_labeling
Processes cardiac CT scan DICOM files to create a labeled dataset

# Project Title  
Processing Cardiac CT DICOM Files for BAV & TAV Patients with CAVD (undergoing TAVI).

## Project Overview
This project provides a complete pipeline for processing, filtering, and labeling cardiac CT DICOM datasets collected from BAV (Bicuspid Aortic Valve) and TAV (Tricuspid Aortic Valve) patients diagnosed with Calcific Aortic Valve Disease (CAVD) and undergoing Transcatheter Aortic Valve Implantation (TAVI).

The goal is to standardize and automate the following steps:
	1.	Select the relevant CT series (typically 70–85% of diastolic phase).
	2.	Preprocess the images (denoising, intensity normalization, smoothing).
	3.	Produce labeled slices suitable for training machine learning models (CNNs, MobileNetV2, YOLOv11 segmentation).

This repository supports researchers working on valve segmentation, calcium quantification, ROI detection, and patient-specific computational biomechanics.

## Installation & Setup
Software Requirements: 
	- Python Version: 3.13.2

Install all required packages via: pip install -r requirements.txt

1. General Purpose: os, pathlib
2. Data Handling: numpy, pandas, pydicom, scipy
3. Image Processing: opencv-python, Pillow, scikit-learn, skimage
3. Data Visualization: matplotlib, seaborn

## Usage
```python
from dicom_read import readscan, choose_series, read_images
from segmentation import image_process, convert_to_uint8

folder = 'data/DICOM/BAV/15_2'
series_paths = readscan(folder)
df_series = choose_series(series_paths)
chosen_series, path = choose_best_series(df_series)

images, dicom = read_images(str(path))
processed, original = image_process(images, dicom)

```

## Documentation

[Documentation](https://linktodocumentation)

## Author
- Maya Sharon
- M.Sc. Mechanical Engineering, Tel-Aviv University
- Email: mayasharon@tau.mail.ac.il 

This [DATASETNAME]readme.txt file was generated on YYYY-MM-DD by [RESEARCHER NAME]

GENERAL INFORMATION
1. Title of Dataset:Cardiac CT DICOM Dataset for BAV & TAV Patients With CAVD (TAVI Cohort)
2. Geographic location:Beilinson Hospital, Petah Tikva, Israel
3. Information about funding sources that supported the collection of the data: 

DATA & FILE OVERVIEW
1. File List: 
|ct_labeling
	|── data
   		|── raw
			|── DICOM
				|── BAV
				|── TAV
		|── processed
			|── yolo_annotations.xlsx
		|── dataset
			|── images
			|── labels
	|── images	
	|── ct_labeling.ipynb
	|── dicom_read.py
	|── label_segmentation.py
	|── dataset_preparation.py
	├── LICENSE
	├── README.md
	├── requirements.txt
	└── .gitignore

2. Code Structure: 
	•	dicom_read.py - Handles DICOM extraction, metadata reading, and series selection.
	•	segmentation.py - Contains image preprocessing, smoothing, and segmentation utilities, preprocesses slices and prepares them for annotation and ML 
	training. 
	•	ct_labeling.ipynb- Notebook for visualizing slices and manually labeling them for ML training.

METHODOLOGICAL INFORMATION

1. Data Collection Method: Cardiac CT scans were acquired using standard clinical protocols for TAVI planning.

2. Data Processing Pipeline: 
	a.	DICOM import using pydicom.
	b.	Series selection based on reconstruction time (70–85% diastole).
	c.	Smoothing and denoising (Gaussian filter, intensity clipping).
	d.	Slice-level labeling for valve classification and calcium segmentation.


3.  Quality Assurance:
	•	Manual validation of selected series
	•	Comparison of processed images vs. original DICOM metadata
	•	Visual quality check for segmentation consistency

Data-Specific Information
CT scans:
1. Number of cases
	• BAV:
	• TAV: 

yolo_annotations.xlsx:
1. Number of cases/rows:

2. Variable List: 
	• slice_pixels – CT slice image
	• bounding box coordinates
	• label – class (valve / calcium / etc.)

##  Results and Evaluation
This project aims to prepare a clean and standardized dataset for future ML tasks such as:
- Aortic valve classification
- Calcium segmentation
- Flow simulation input preparation
- CNN feature extraction
- YOLOv11 valve detection

Evaluation metrics (to add later):
- Dice coefficient
- Intersection-over-Union (IoU)
- Accuracy of series selection


## License
??


