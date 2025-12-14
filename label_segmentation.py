from pydicom import Dataset
import numpy as np
import matplotlib.pyplot as plt
from skimage import filters,exposure, morphology,measure
import cv2
from scipy.ndimage import median_filter,gaussian_filter
from scipy.interpolate import interp1d
from skimage.draw import polygon
from numpy.typing import NDArray
from dataclasses import dataclass
from matplotlib.patches import Rectangle

@dataclass
class ValveRegion:
    y_top: int
    y_bottom: int
    x_left: int
    x_right: int


def image_process(images: list[NDArray],
                  dicom: list[Dataset]
                  ) -> tuple[NDArray, NDArray]:
    """Convert to Hounsfield Units and apply Gaussian smoothing to reduce noise

    Args:
        images (list[NDArray]): List of 2D pixel arrays
        dicom (list[Dataset]): List of DICOM datasets

    Returns:
        tuple[NDArray, NDArray]: smoothed 3D array in HU, original 3D array in HU
    """

    image = np.stack(images) 
    image = image.astype(np.int16)
    image[image == -2000] = 0

    for slice_number in range(len(dicom)): 
        
        intercept = dicom[slice_number].RescaleIntercept
        slope = dicom[slice_number].RescaleSlope
        
        if slope != 1:
            image[slice_number] = slope * image[slice_number].astype(np.float64)
            image[slice_number] = image[slice_number].astype(np.int16)
            
        image[slice_number] += np.int16(intercept)

    images_arr = np.array(image, dtype=np.int16)

    smoothed_images = [] 
    for i, img in enumerate(images_arr):
        smoothed = filters.gaussian(img, sigma=0.5, preserve_range=True) 
        smoothed_images.append(smoothed)

    return np.array(smoothed_images), np.stack(images)

def convert_to_uint8(smoothed_images: NDArray,    
                     center: int = 0,
                     width: int = 2000
                     ) -> NDArray[np.uint8]:
    
    """Convert HU images to uint8 using windowing (range 0-255)

    Args:
        smoothed_images (NDArray[np.float64]): Array of images in Hounsfield Units
        center (int, optional): midpoint of HU range to display
        width (int, optional): range of HU values to display
    Returns:
        NDArray[np.uint8]: Array of unsigned 8-bit integer images (0-255)
    """
    min_hu = center - width // 2
    max_hu = center + width // 2

    windowed = np.clip(smoothed_images, min_hu, max_hu) 
    imguint8 = ((windowed - min_hu) / (max_hu - min_hu) * 255).astype(np.uint8)

    return imguint8





def prepare_images_to_crop(images: NDArray[np.uint8],
                           dicom: list[Dataset],
                           exposure_range: int=(150, 255)
                           ) -> tuple[NDArray[np.uint8],NDArray[np.uint16]]:
    """Process images for best visualization of the valve:
        smooth noise, normalize to uint8 range, and apply intensity rescaling to enhance contrast.
    
    Args:
        images (NDArray[np.uint8]): List of 2D pixel arrays from DICOM files.
        dicom (list[Dataset]): List of DICOM dataset objects containing metadata.
        exposure_range (int, optional): Min and max intensity values for contrast enhancement (default: 150-255)

    Returns:
        tuple[NDArray[np.uint8],NDArray[np.uint16]]: tuple: (contrast-enhanced uint8 images, original int16 HU images)
    """
    smoothed_images, original_images = image_process(images, dicom) 
    img_8int = convert_to_uint8(smoothed_images)
    images_exposure = [exposure.rescale_intensity(image, exposure_range) for image in img_8int]
    exposure_images = np.array(images_exposure)
    print('✓ Images have been processed')
    return exposure_images, original_images



def plot_for_crop(exposure_images: NDArray[np.uint8],
                  image_idx: int,
                  valve_region: ValveRegion) -> None:
    
    """Display full slice and cropped region to help select optimal valve boundaries.

    Args:
        exposure_images (NDArray[np.uint8]): Contrast-enhanced CT image stack
        image_idx (int): Index of the slice to display
        y_top (int): Top boundary of the crop box
        y_bottom (int): Bottom boundary of the crop box
        x_left (int): Left boundary of the crop box
        x_right (int): Right boundary of the crop box
    """
    y_top, y_bottom  = valve_region.y_top, valve_region.y_bottom
    x_left, x_right = valve_region.x_left, valve_region.x_right
    images_crop = exposure_images[:, y_top : y_bottom, x_left : x_right]
    crop_height, crop_width = y_bottom - y_top, x_right - x_left

    print(f"{'='*100}\nSlice: {image_idx + 1} / {len(exposure_images)}\n"
          f"Current crop: y[{y_top}:{y_bottom}], x[{x_left}:{x_right}]\n"
          "Adjust boundaries until the valve is centered and fills most of the cropped region.\nStart with a wide crop, then gradually tighten until you find the optimal size."
          f"\n{'='*100}")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 5))
    
    ax1.imshow(exposure_images[image_idx], cmap='gray')
    ax1.set_title('Full Slice', fontsize=12)

    ax2.imshow(images_crop[image_idx], cmap='gray')
    ax2.set_title(f'Cropped Valve Region', 
                  fontsize=12)

    ax3.imshow(exposure_images[image_idx], cmap='gray')
    ax3.set_title(f'Full Slice (with crop box)', fontsize=12)

    rect = Rectangle(
        (x_left, y_top), 
        crop_width, 
        crop_height,
        linewidth=1, 
        edgecolor='blue', 
        facecolor='none',
        linestyle='--'
    )
    ax3.add_patch(rect)

    plt.tight_layout()
    plt.show()


def mask_valve(im_valve: NDArray[np.uint8], 
               val_range: tuple[int,int] = (135, 255)
               ) ->  NDArray[np.uint8]:
    
    image = exposure.rescale_intensity(im_valve, val_range)
    mask_im = image.copy()
    mask_im[mask_im < 50] = 0
    seed_fill = np.copy(mask_im)
    seed_fill[1:-1, 1:-1] = image.max()
    filled_image = morphology.reconstruction(seed_fill, mask_im, method='erosion')
    grayscale_img = (filled_image > 0).astype(np.uint8) * 255
    filttred_image = median_filter(grayscale_img, size=6)
  
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(filttred_image, connectivity=8)
    
    if num_labels > 1:
        largest_idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        val_mask = (labels == largest_idx).astype(np.uint8) * 255
    else:
        val_mask = np.zeros_like(filttred_image)

    return val_mask

def poly_valve(val_mask: NDArray[np.uint8]
               ) -> NDArray[np.float64]:
    binary_mask = (val_mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    
    if len(contours) == 0:
        return np.array([])
    
    contour = max(contours, key=cv2.contourArea)
    num_points = 250
    contour_length = len(contour)
    step = max(1, contour_length // num_points)
    valve_sampled_points = contour[::step].reshape(-1, 2)

    if len(contours) == 0:
        return np.empty((0, 2), dtype=np.float64) 
    
    return valve_sampled_points

def mask_calcium_old(im_valve:  NDArray[np.uint8], 
                 valve_points: NDArray[np.float64] | None, 
                 cal_range: tuple[int,int] = (180, 255)) -> NDArray[np.uint8]:

    # Convert to grayscale if needed
    if len(im_valve.shape) == 3:
        im_valve = cv2.cvtColor(im_valve, cv2.COLOR_BGR2GRAY)
    
    # Adjusted intensity range for better calcium detection
    image_cal = exposure.rescale_intensity(im_valve, in_range=cal_range)
    mask_im_cal = image_cal.copy()
    
    # Lower threshold to capture more calcium
    mask_im_cal[mask_im_cal < 50] = 0
    
    seed_fill_cal = np.copy(mask_im_cal)
    seed_fill_cal[1:-1, 1:-1] = image_cal.max()
    filled_image_cal = morphology.reconstruction(seed_fill_cal, mask_im_cal, method='erosion')
    grayscale_imgcal = (filled_image_cal > 0).astype(np.uint8) * 255
    
    # Stronger median filter
    filttred_image_cal = median_filter(grayscale_imgcal, size=6)
    
    # Remove very small calcium deposits (noise)
    binary_clean = filttred_image_cal > 0
    binary_clean = morphology.remove_small_objects(binary_clean, min_size=10)
    
    # Fill small holes within calcium regions
    binary_clean = morphology.remove_small_holes(binary_clean, area_threshold=10)
    
    calcium_mask = binary_clean.astype(np.uint8) * 255
    

    if valve_points is not None and len(valve_points) > 0:
        # Create polygon mask from valve points
        polygon_mask = np.zeros_like(calcium_mask, dtype=np.uint8)
        rr, cc = polygon(valve_points[:, 1], valve_points[:, 0], calcium_mask.shape)
        polygon_mask[rr, cc] = 255
        
        # Keep only calcium inside valve
        calcium_mask = cv2.bitwise_and(calcium_mask, polygon_mask)
    
    return calcium_mask

def mask_calcium(im_valve,cal_range):
        
        cal_mask = exposure.rescale_intensity(im_valve, cal_range)

        return cal_mask

def interpolate_contour(contour: NDArray, 
                        num_points: int=150
                        )-> NDArray:
    contour = contour.reshape(-1, 2)
    
    # Close the contour by adding first point at the end
    contour_closed = np.vstack([contour, contour[0]])
    
    # Calculate cumulative distance along contour
    distances = np.sqrt(np.sum(np.diff(contour_closed, axis=0)**2, axis=1))
    cumulative_distances = np.concatenate([[0], np.cumsum(distances)])
    
    # Create interpolation functions for x and y
    fx = interp1d(cumulative_distances, contour_closed[:, 0], kind='linear')
    fy = interp1d(cumulative_distances, contour_closed[:, 1], kind='linear')
    
    # Sample at equal intervals
    new_distances = np.linspace(0, cumulative_distances[-1], num_points, endpoint=False)
    
    # Get new points
    new_x = fx(new_distances)
    new_y = fy(new_distances)
    
    return np.column_stack([new_x, new_y])

def poly_calcium(calcium_mask: NDArray[np.uint8]
                 ) -> list[NDArray[np.float64]]:
    contours, _ = cv2.findContours(calcium_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    calcium_sampled_points = []
    num_points = 300

    for contour in contours:
        if len(contour) > 0:
            sampled_points = interpolate_contour(contour, num_points)
            calcium_sampled_points.append(sampled_points)
    
    return calcium_sampled_points


@dataclass
class Valve_Cal_Seg:
    img: NDArray[np.uint8]
    valve_mask: NDArray[np.uint8]
    valve_points: NDArray[np.float64] 
    cal_mask: NDArray[np.uint8]
    cal_points: list[NDArray[np.float64]]

def imgsegmentation(image_path: str,
                    valve_region: ValveRegion,
                    val_range: tuple[int,int],
                    cal_range: tuple[int,int]
                    ) -> Valve_Cal_Seg:
    """ Valve and Clacium segmentation for segmentation model

    Args:
        image_path (str): Path to the image
        model_path (str): Path to the pre-trained wieghts for the valve detection model
        val_range (tuple[int,int]): Intensity range for valve segmentation (min, max)
        cal_range (tuple[int,int]): Intensity range for calcium segmentation (min, max)

    Returns:
        Valve_Cal_Seg: segmentation results
    """
    y_top, y_bottom  = valve_region.y_top, valve_region.y_bottom
    x_left, x_right = valve_region.x_left, valve_region.x_right

    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = img[y_bottom:y_top,x_left:x_right]
    img_float = img.astype('float32')
    img_smoothed = gaussian_filter(img_float.astype(float), sigma=0.5)

    val_mask = mask_valve(img, val_range)
    val_mask_smooth = gaussian_filter(val_mask.astype(float), sigma=0.2)
    valve_points = measure.find_contours(val_mask_smooth, level=25)

    cal_mask = mask_calcium(img, cal_range)
    cal_points = measure.find_contours(cal_mask, level=5)
        
    return Valve_Cal_Seg(
            img=img_smoothed,
            valve_mask=val_mask_smooth,
            valve_points=valve_points,
            cal_mask=cal_mask,
            cal_points=cal_points
            )

def plot_segmentation(Valve_Cal_Seg):
    fig, ax = plt.subplots(1, 4, figsize=(16, 4))

    img = Valve_Cal_Seg.img
    mask_smooth = Valve_Cal_Seg.valve_mask
    mask_cal = Valve_Cal_Seg.cal_mask
    contours_cal = Valve_Cal_Seg.cal_points
    contours_val = Valve_Cal_Seg.valve_points

    ax[0].imshow(img, cmap='gray')
    ax[0].set_title('Original Valve Image')
    ax[0].axis('off')

    ax[1].imshow(img, cmap='gray')
    val_overlay = np.zeros((*mask_smooth.shape, 3))
    val_overlay[mask_smooth > 0] = [0, 0, 1] 
    ax[1].imshow(val_overlay, alpha=0.3)
    ax[1].set_title('Valve Polygon')
    ax[1].axis('off')

    ax[2].imshow(img, cmap='gray')
    val_overlay = np.zeros((*mask_smooth.shape, 3))
    val_overlay[mask_smooth > 0] = [0, 0, 1]  
    cal_overlay = np.zeros((*mask_cal.shape, 3))
    cal_overlay[mask_cal > 0] = [1, 0, 0]
    ax[2].imshow(cal_overlay, alpha=0.4)
    ax[2].imshow(val_overlay, alpha=0.2)
    ax[2].set_title('Valve + Calcium Masks')
    ax[2].axis('off')

    ax[3].imshow(img, cmap='gray')
    for contour in contours_cal:
        xs = contour[:, 1]
        ys = contour[:, 0]
        ax[3].plot(xs, ys, '-r', linewidth=1)
    for contour in contours_val:
        xs = contour[:, 1]
        ys = contour[:, 0]
        ax[3].plot(xs, ys, '-b', linewidth=1)
    ax[3].set_title('Calcium Polygon (High-Res Contour)')
    ax[3].axis('off')

    plt.tight_layout()
    plt.show()

