from pydicom import dcmread, Dataset
import os
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
import re
from numpy.typing import NDArray


def readscan(folder_scan: str) -> list[Path]:
    """From the DICOM folder, extracting pathes for each serire

    Args:
        folder_scan (str | Path): DICOM folder

    Returns:
        list[str | Path]: List of series paths
    """

    ct_series = np.array(os.listdir(folder_scan))
    series_path = []
    for i in range(len(ct_series)):
        path_scan = Path(folder_scan) / ct_series[i]
        series_path.append(path_scan)

    print('✓ Scan reading complete')
    return series_path

def readslice(series: Path) -> tuple[list[NDArray[np.int16]],list[Dataset]]: 
    """For each folder, the function read each slice and append the pixels for each slice

    Args:
        series (Path): ct scan series

    Returns:
        list[NDArray] | list[dcm]: returns a list of the dicom properties and the pixels array
    """
    slices = os.listdir(series)
    series_arr = []
    ds_ar = []
    for slice in slices:
        path_slices = Path(series) / slice
        ds = dcmread(path_slices) 
        if hasattr(ds, "SeriesDescription") and "%" in str(ds.SeriesDescription):
        # if ds.SeriesDescription in ("70%", "75%", "80%", "85%"):
            ds_ar.append(ds)
            arr = ds.pixel_array
            series_arr.append(arr)
        
        else:
            continue

    return series_arr, ds_ar

# def choose_series(series_path: list[Path]) -> pd.DataFrame:
def select_relevant_series(series_path: list[Path]) -> pd.DataFrame:
    """Select all the series that are relvent to the processing

    Args:
        series_path (list[Path]): _description_

    Returns:
        pd.DataFrame: series pathes and DICOM properties 
    """
    relevant_series_lst = []
    for i in range(len(series_path)):
        # print(f'Reading series {[i]}')
        
        try: 
            series_arr, ds_ar = readslice(f"{series_path[i]}")
            if ds_ar == []:
                continue
            else: 
                relevant_series_lst.append([series_path[i],
                                            ds_ar[0].SeriesDescription,
                                            ds_ar[0].SliceThickness,
                                            ds_ar[0].PixelSpacing, 
                                            len(series_arr)]
                                            )
        except: 
            continue

    df_series = pd.DataFrame(relevant_series_lst, columns=['path',
                                                           'Series',
                                                           'Slice_Thickness',
                                                           'Pixel_Spacing',
                                                           'number_slices']).sort_values(by='Slice_Thickness',ascending=True)
                                                           
    
    print(f"\nRelevant_series:\n"
          f"{df_series}")
    
    return df_series

def choose_best_series(df: pd.DataFrame) -> tuple[pd.DataFrame,Path]:
    """Choose the best serie to analys, takes the DICOM porperties and decied which one is the best fit when 
        75% precent and slice thickness < 1 are the optimal

    Args:
        df (pd.DataFrame): df_series from the function select_relevant_series

    Returns:
        pd.DataFrame | Path: The choosen path and a Dataframe with the series attribute 
    """
    df = df.copy()
    df['Series'] = df['Series'].astype(str).str.strip()

    df = df[df['Series'].apply(lambda x: bool(re.fullmatch(r'\s*\d{2}\s*%\s*', x)))]
    if df.empty:
        print("No valid numeric percentage series.")
        return None

    df = df[(df['Slice_Thickness'] <= 2) & (df['number_slices'] >= 100)].copy()
    if df.empty:
        print("All series filtered out (thickness >2 or slices <100).")
        return None

    df['percent'] = df['Series'].str.extract(r'(\d{2})').astype(int)
    priority_order = ['75%', '70%', '80%', '85%', '90%', '65%', '60%', '50%', '45%']
    df['priority_rank'] = df['Series'].apply(
        lambda x: priority_order.index(x.strip()) if x.strip() in priority_order else len(priority_order)
    )

    df['is_preferred_phase'] = df['percent'].between(70, 90)

    df_sorted = df.sort_values(
        by=['is_preferred_phase', 'Slice_Thickness', 'number_slices', 'priority_rank'],
        ascending=[False, True, True, True]
    ).reset_index(drop=True)

    chosen = df_sorted.iloc[[0]]

    chosen_path = chosen.iloc[0]['path']

    print(f'Best series:\n {chosen}')
    
    return chosen, chosen_path

def read_images(serie_path: list[Path],
                start_idx: int = 0,
                end_idx: int = -1) -> tuple[list[NDArray],list[Dataset]]:
    """ Read the images of the slices 

    Args:
        serie_path (list[Path]): the serie path
        start_idx (int, optional): for slicing
        end_idx (int, optional): for slicing

    Returns:
        tuple[list[NDArray],list[Dataset]]: return a list of images for each slice and a list of dicoms.
    """
    scan_images = [] 
    serie_arr = np.sort(np.array(os.listdir(serie_path)))
    scan_dicom = []
    for slice in serie_arr: 
        # path_slices = f'{serie_path}/{slice}'
        path_slices = Path(serie_path) / slice
        dicom_slice = dcmread(path_slices)
        scan_dicom.append(dicom_slice)
        scan_images.append(dicom_slice.pixel_array)

    images = scan_images[start_idx:end_idx]
    dicom = scan_dicom[start_idx:end_idx]

    print("\n✓ Finished reading images and DICOM files\n")
    
    return images, dicom


def is_scan_already_labeled(series_path: str | Path, labeld_scans: pd.DataFrame | Path | str) -> bool: ## Chagne also check the StudyInstanceUID !!!!!!!
    labeled = False
    for path in labeld_scans:  
        try:
            path_scan = Path(path).parent
            if Path(series_path) == path_scan:
                labeled = True 
                break

        except:
            continue

    if labeled: 
        print('*****'*13)
        print('This scan has already been labeled, move to the next scan')
        print('*****'*13)
    else:     
        print('*****'*8)
        print('Move on and process this scan :)')
        print('*****'*8)
    

    return labeled

def new_df(new=True):
    if new:
        scan_bbox_df = pd.DataFrame(columns=['path', 'created_date', 'StudyInstanceUID', 'class_id', 'ValveRegion', 'yolo_label'])
        scan_pixel_df = pd.DataFrame()

        return scan_bbox_df,scan_pixel_df
    