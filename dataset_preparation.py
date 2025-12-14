import pandas as pd
import numpy as np
from PIL import Image
from numpy.typing import NDArray
from pathlib import Path
from dataclasses import dataclass, asdict 
from datetime import date
from pydicom import Dataset
from itertools import chain
import dicom_read
@dataclass
class ValveRegion:
    y_top: int
    y_bottom: int
    x_left: int
    x_right: int

@dataclass
class BBox_data:
    path: str | Path
    created_date: date
    StudyInstanceUID: str
    class_id: int | str
    ValveRegion: ValveRegion
    yolo_label: str


def bbox_to_yolo_format(ValveRegion:ValveRegion,
                has_valve: bool = True,
                class_id: int = 0,
                image_width: int=512,
                image_height: int=512) -> str | None:
    """Crop size to a yolo format 

    Args:
        y_top (int): Top boundary of the crop box
        y_bottom (int): Bottom boundary of the crop box
        x_left (int): Left boundary of the crop box
        x_right (int): Right boundary of the crop box
        has_valve (bool, optional): True/False
        class_id (int, optional): 0 - if has_valve=True
        image_width (int, optional): Defaults to 512.
        image_height (int, optional): Defaults to 512.

    Returns:
        str | None: yolo format label is valve, None if not valve
    """
    if not has_valve:
        print("Slice doesn't contain a valve - the label is None ")
        return None

    y_top, y_bottom  = ValveRegion.y_top, ValveRegion.y_bottom
    x_left, x_right = ValveRegion.x_left, ValveRegion.x_right

    x_center = ((x_left + x_right) / 2) / image_width
    y_center = ((y_top + y_bottom) / 2) / image_height
    width = (x_right - x_left) / image_width
    height = (y_bottom - y_top) / image_height
    yolo_label = f" {class_id} {x_center:.4f} {y_center:.4f} {width:.4f} {height:.4f}"

    print(f"Label: class={class_id}, center=({x_center:.3f}, {y_center:.3f}), "
          f"width={width:.3f}, height={height:.3f}\n")

    return yolo_label


def labeling_to_df(path: str | Path,
                    ValveRegion: ValveRegion,
                    dicom_: Dataset,
                    class_id: int = 1,
                    has_valve: bool = True
                    ) -> pd.DataFrame: 
    """"""

    if not has_valve:
        bbox = BBox_data(path = path,
                        created_date = date.today(),
                        StudyInstanceUID = dicom_.StudyInstanceUID,
                        class_id=0, 
                        ValveRegion= ValveRegion,
                        yolo_label='',
                        )
    else:    
        yolo_label = bbox_to_yolo_format(ValveRegion)
        bbox = BBox_data(path = path,
                        created_date = date.today(),
                        StudyInstanceUID = dicom_.StudyInstanceUID,
                        class_id=1,
                        ValveRegion=ValveRegion,
                        yolo_label=yolo_label,
                        )    
    
    print("Data frame:\n"
            f"{pd.DataFrame([bbox])}")
    
    return pd.DataFrame([bbox])

def pixels_to_df(image: NDArray[np.uint16]) -> pd.DataFrame:

    pixels_df = pd.DataFrame({'pixels': image.flatten().flatten()})

    print("\nSlices Array:\n"
        f"{pixels_df}")
    
    return pixels_df 


def process_non_valve_slices(not_valve_idx_1: int,
                             not_valve_idx_2:int,
                             exposure_images: list[NDArray],
                             chosen_path: str | Path,
                             dicom: Dataset) -> tuple[pd.DataFrame,pd.DataFrame]:
    scan_bbox_not_df,scan_pixel_not_df = dicom_read.new_df(True) 
    ValveRegion_not = ValveRegion(0,512,0,512)
    not_valve_images_1 = exposure_images[0:not_valve_idx_1]
    not_valve_images_2 = exposure_images[not_valve_idx_2:-1]
    
    pixel_dfs = []
    bbox_dfs = []
    for im in chain(not_valve_images_1, not_valve_images_2): 
        pixels = pixels_to_df(im)
        pixel_dfs.append(pixels)
        bbox_data = labeling_to_df(chosen_path, ValveRegion_not, dicom[0], class_id=0, has_valve=False)
        bbox_dfs.append(bbox_data)

    scan_pixel_not_df = pd.concat([scan_pixel_not_df] + pixel_dfs, axis=1)
    scan_bbox_not_df = pd.concat([scan_bbox_not_df] + bbox_dfs)

    return scan_pixel_not_df, scan_bbox_not_df


def write_data_to_csv(data_dir: str | Path,
                      pixels_data: pd.DataFrame,
                      bbox_data: pd.DataFrame) -> None:
    
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    
    pixel_file = data_dir / 'pixels.csv'
    bbox_file = data_dir / 'bbox_data.csv'

    if pixel_file.exists():
        existing_pixels = pd.read_csv(pixel_file)
        combined_pixels = pd.concat([existing_pixels, pixels_data], axis=1)
        combined_pixels.columns = range(len(combined_pixels.columns))
    else:
        combined_pixels = pixels_data

    if bbox_file.exists():
        existing_bbox = pd.read_csv(bbox_file)
        combined_bbox = pd.concat([existing_bbox, bbox_data], ignore_index=True)
    else:
        combined_bbox = bbox_data
    
    combined_pixels.to_csv(pixel_file, index=False)
    combined_bbox.to_csv(bbox_file, index=False)
    
    print(f"Successfully saved data to {data_dir}")

def read_csv_to_df(data_dir: str | Path) -> tuple[pd.DataFrame, list[NDArray], pd.DataFrame]:
    
    data_dir = Path(data_dir)
    pixel_file = data_dir / 'pixels.csv'
    bbox_file = data_dir / 'bbox_data.csv'
    
    print(f"Reading data from CSV files in: {data_dir}\n")
    
    df_bbox_data = pd.read_csv(bbox_file)
    df_pixels = pd.read_csv(pixel_file)
    
    pixels_images_lst = [df_pixels[pixel].values.reshape(512, 512) for pixel in df_pixels.columns.values]
    
    print(f"Loaded {len(df_bbox_data)} bounding boxes and {len(df_pixels.columns)} image slices")
    
    return df_pixels, pixels_images_lst, df_bbox_data


def remove_duplicates(df_pixels: pd.DataFrame,
                      df_bbox_data: pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame]: 

    duplicated_mask = df_bbox_data.duplicated(subset='yolo_format')
    duplicated_indices = df_bbox_data.index[duplicated_mask].tolist()

    df_pixels_clean = df_pixels.drop(duplicated_indices, axis=1)
    df_bbox_clean = df_bbox_data.drop_duplicates(subset='yolo_format')

    return df_pixels_clean, df_bbox_clean

def array_to_image(image,
                   output_dir,  
                   idx,
                   prefix: str = "image",
                   start_idx: int = 0,
                   file_format: str = "png"):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    img_name = f"{prefix}_{start_idx + idx}.{file_format}"  
    file_path = output_dir / img_name
    image = Image.fromarray(image)
    image.save(file_path)
    
    print(f"Saved images to {output_dir}")  

def save_labels_to_txt(yolo_labels: list[str] | pd.Series,
                       output_dir: str | Path, 
                       prefix: str = "label",
                       start_idx: int = 0) -> None:
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for idx, yolo_label in enumerate(yolo_labels):
        txt_name = f"{prefix}_{start_idx + idx}.txt"
        file_path = output_dir / txt_name
        
        with open(file_path, 'w') as f:
            f.write(str(yolo_label))
    
    # print(f"Saved {len(yolo_labels)} label files to {output_dir}")

def save_data_to_yolo(df_pixels: pd.DataFrame,
                      df_bbox_data: pd.DataFrame,
                      output_dir: str | Path ) -> None:

    images_array = [
            df_pixels[col].values.reshape(512,512)
            for col in df_pixels.columns
            ]
    
    # Save images
    img_output_dir = Path(output_dir) / 'images'
    for i, col_name in enumerate(df_pixels.columns):
        im_pixel = df_pixels[col_name].values.reshape(512,512).astype(np.uint8)
        array_to_image(im_pixel,img_output_dir,i)
    
    # Save labels
    labels_bbox_output_dir = Path(output_dir) / 'labels'
    save_labels_to_txt(df_bbox_data['yolo_format'], labels_bbox_output_dir)
    
    print(f"Saved {len(images_array)} images and labels to {output_dir}")





# def save_labels_and_array_for_model(data_excel_path: str|Path,
#                                     output_dir_im: str | Path,  
#                                     output_dir_label: str | Path,  
#                                     prefix: str = "image",
#                                     start_idx: int = 0,
#                                     file_format: str = "png") -> None:
    

#     df_pixels, pixels_images_lst, df_bbox_data = read_excel_to_df(data_excel_path)
#     df_pixels_clean, df_bbox_clean = remove_duplicates(df_pixels,df_bbox_data)

    #Save images, Save for YOLO, Save for CNN 



    # output_dir_im = Path(output_dir_im)
    # output_dir_im.mkdir(parents=True, exist_ok=True)
    
    # output_dir_label = Path(output_dir_label)
    # output_dir_label.mkdir(parents=True, exist_ok=True)
    

    # for idx, img_array in enumerate(array):
    #     img_name = f"{prefix}_{start_idx + idx}.{file_format}"  
    #     file_path = output_dir_im / img_name
    #     Image.fromarray(img_array).save(file_path)
    
    # print(f"Saved {len(array)} images to {output_dir}")  


# def save_data_to_CNN(array: NDArray,
#                         output_dir: str | Path,  
#                         prefix: str = "image",
#                         start_idx: int = 0,
#                         file_format: str = "png") -> None:

#     output_dir = Path(output_dir)
#     output_dir.mkdir(parents=True, exist_ok=True)
    
#     for idx, img_array in enumerate(array):
#         img_name = f"{prefix}_{start_idx + idx}.{file_format}"  
#         file_path = output_dir / img_name
#         Image.fromarray(img_array).save(file_path)
    
#     print(f"Saved {len(array)} images to {output_dir}")  



#To avoid drop_duplicates: 
    # df_pixels_clean = df_pixels.T.drop_duplicates(keep='last').T
    # df_bbox_clean = df_bbox_data.drop_duplicates(keep='last')

# Load back
# df.to_excel('image.xlsx', index=False)
# df_loaded = pd.read_excel('image.xlsx')
# recovered_image = df_loaded['pixels'].values.reshape(512, 512)
# print(recovered_image.shape)  # (512, 512)
