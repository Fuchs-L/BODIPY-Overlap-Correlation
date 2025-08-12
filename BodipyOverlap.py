#%%
from image_loader import ImageLoader
from image_visualizer import ImageVisualizer
from image_processor import ImageProcessorCV as improcv
from image_processor import ImageTransformer as imtrans
from image_processor import ImageProcessorScikit as improkit
from image_processor import ImageOverlapProcessor as imover
import matplotlib.pyplot as plt
import numpy as np
import skimage as skim
import cv2
from skimage import measure, morphology
from skimage.transform import rescale, resize
from skimage import io, transform
from skimage.registration import phase_cross_correlation
from scipy.ndimage import shift as nd_shift
from scipy.ndimage import label, center_of_mass
from scipy.ndimage import map_coordinates
from scipy.spatial.distance import cdist
from scipy.interpolate import Rbf
import pandas as pd
from PIL import Image




loader = ImageLoader()
mrc_data, mrc_dimensions, mrc_file = loader.load_mrc_data(
    r'C:\Users\leonf\OneDrive\Desktop\Segmentirung20241907\Bilddaten\zwei\SXTSAM_10923_5_grid1_NP_2h\SXTSAM10923_5_grid1_NP_2h_reconstruction_SIRT_50.mrc'
)

#Projection and filtering
projekt_mrc = improkit.intensity_projection(mrc_data)
gausFiltert_mrc = improkit.apply_gaussian_filter(projekt_mrc)
mapt_mrc = improkit.map_to_0_255(gausFiltert_mrc)
claheFilterd_mrc = (improkit.apply_clahe(mapt_mrc) * 255).astype(np.uint8)
claheFilterd_mrc = improkit.invert_image(claheFilterd_mrc)
threshold_otsu_mrc = improkit.apply_threshold(claheFilterd_mrc, 'threshold_otsu')

filtered_threshold_mrc = improcv.erode_to_separate_segments(threshold_otsu_mrc, iterations=2)
filtered_threshold_mrc = imtrans.filter_by_segment_size(filtered_threshold_mrc, min_size=150, max_size=10000)
filtered_threshold_mrc = imtrans.filter_border_regions(filtered_threshold_mrc)


cv2.imwrite('projekt_mrc.png', improkit.map_to_0_255(projekt_mrc).astype(np.uint8))


# Defining pixel sizes in nanometres (nm)
pixel_size_mrc = 28.883  # Pixelgröße des MRC-Bildes in nm
pixel_size_tiff = 120.0  # Pixelgröße des TIFF-Bildes in nm


loader1 = ImageLoader()
tiff_data, tiff_dimensions = loader1.load_tiff_data(
    r'C:\\Users\\leonf\\OneDrive\\Desktop\\Segmentirung20241907\\Bilddaten\\zwei\\SXTSAM_10923_5_grid1_NP_2h\\SXTSAM10923_5_grid1_NP_2h_VLM_SRRF.tif'
)


tiff_image = tiff_data[1]
# ImageVisualizer.show_image(tiff_data[1], 'CLAHE 1 TIFF-Bild', LastImage=False)

# ImageVisualizer.show_image(tiff_data[2], 'CLAHE 2 TIFF-Bild', LastImage=True)


gausFiltert_tiff = improcv.apply_gaussian_filter(tiff_image)
mapt_tiff = improkit.map_to_0_255(gausFiltert_tiff)
claheFilterd_tiff = (improkit.apply_clahe(mapt_tiff) * 255).astype(np.uint8)


ImageVisualizer.show_image(claheFilterd_tiff, 'CLAHE gefiltertes TIFF-Bild', LastImage=False)

_, binary_image_tiff = cv2.threshold(claheFilterd_tiff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)    #Sometimes the noise in the image prevails despite filtering. In this case, the threshold value must be adjusted.

ImageVisualizer.show_image(binary_image_tiff, 'Threshold Otsu TIFF', LastImage=False)

# Calculation of magnification factors for subsequent image adjustment
shape_mrc = np.shape(mrc_data)
shape_tiff = np.shape(tiff_image)

magx, magy = imtrans.get_magnification(shape_tiff, shape_mrc, pixel_size_tiff, pixel_size_mrc)


roibox = imtrans.get_roiBOX(magx, magy, shape_tiff)     # Calculation of the region of interest (ROI) box based on the magnification factors


bounding_box = imtrans.get_bounding_box(binary_image_tiff, box_size_x=int(roibox[0]), box_size_y=int(roibox[1])) # Interactive selection of a bounding box on the binary TIFF image to define the region of interest

# If no bounding box has been drawn, throw an error
if bounding_box is None: 
    raise ValueError("Keine Bounding-Box gezeichnet. Bitte erneut ausführen.")

binary_image_tiff_shaped = imtrans.filter_array_by_XY_range(
    binary_image_tiff,
    x_min=bounding_box[0][1],
    x_max=bounding_box[1][1],
    y_min=bounding_box[0][0],
    y_max=bounding_box[1][0]
)


image1_binary = filtered_threshold_mrc   
image2_binary = binary_image_tiff_shaped 


# Resize the two binary images to achieve the same dimensions
if image1_binary.shape != image2_binary.shape:
    new_shape = (
        max(image1_binary.shape[0], image2_binary.shape[0]),
        max(image1_binary.shape[1], image2_binary.shape[1])
    )

    image1_resized = transform.resize(image1_binary, new_shape, anti_aliasing=False, preserve_range=True)
    image2_resized = transform.resize(image2_binary, new_shape, anti_aliasing=False, preserve_range=True)


    image1_resized = (image1_resized > 0.5).astype(np.uint8)  # Werte auf 0/1 setzen
    image2_resized = (image2_resized > 0.5).astype(np.uint8)  # Werte auf 0/1 setzen
else:

    image1_resized = image1_binary
    image2_resized = image2_binary

shift, error, diffphase = phase_cross_correlation(image1_resized, image2_resized, space='real')


image2_shifted = nd_shift(image2_resized, shift=shift)



image1_array = image1_resized
image2_array = image2_shifted

y_min, y_max = -10, 25
x_min, x_max = -10, 10
best_cost, best_shift, best_scale_x, best_scale_y, best_overlapping_area ,shifted_image21= imover.optimize_alignment(image1_array, image2_array, x_min, x_max, y_min, y_max, scale_range_x=(1, 1.1), scale_range_y=(1, 1.1), scale_steps=4, debug=True)
print(best_shift)
print(best_scale_x)
print(best_scale_y)
ImageVisualizer.show_image(shifted_image21, 'Schleife', LastImage=False)








# Scale and shift the second image
adjusted_image2 = imtrans.scale_and_crop(image2_array, best_scale_x,best_scale_y, image1_array.shape)
adjusted_image2 = np.roll(adjusted_image2, shift=(best_shift[0], best_shift[1]), axis=(1, 0))

ImageVisualizer.show_image(adjusted_image2, '5Nach schleife-Bild', LastImage=False)

ImageVisualizer.show_image(adjusted_image2*image1_array, 'multeld', LastImage=False)

# Find unique shared centers
merged_centers = imover.find_unique_shared_centers(image1_array, adjusted_image2)

# Convert unique shared centers to a pandas DataFrame for better readability
unique_centers_array = pd.DataFrame(
    [(f"Image 1: ({c1[0]:.2f}, {c1[1]:.2f})", f"Image 2: ({c2[0]:.2f}, {c2[1]:.2f})")
     for c1, c2 in merged_centers],
    columns=["Segment Center in Image 1", "Segment Center in Image 2"]
)

print(unique_centers_array)

ImageVisualizer.visualize_overlay_with_connections(image1_array, adjusted_image2, merged_centers)

ImageVisualizer.visualize_colored_overlay_with_connections(image1_array, adjusted_image2, merged_centers)


# Extract corresponding points from unique_shared_centers
source_points = np.array([c1 for c1, _ in merged_centers])  # Centers from Image 1
target_points = np.array([c2 for _, c2 in merged_centers])  # Centers from Image 2

# Separate x and y coordinates
source_x, source_y = source_points[:, 1], source_points[:, 0]
target_x, target_y = target_points[:, 1], target_points[:, 0]


rbf_x = Rbf(source_x, source_y, target_x, function='thin_plate', smooth=1)
rbf_y = Rbf(source_x, source_y, target_y, function='thin_plate', smooth=1)

# Apply transformation to the entire grid of adjusted_image2
grid_y, grid_x = np.meshgrid(np.arange(adjusted_image2.shape[0]), np.arange(adjusted_image2.shape[1]), indexing='ij')
warped_x = rbf_x(grid_x, grid_y)
warped_y = rbf_y(grid_x, grid_y)


# Interpolate the values of adjusted_image2 to the warped coordinates
warped_image2 = map_coordinates(adjusted_image2, [warped_y.ravel(), warped_x.ravel()], order=1).reshape(adjusted_image2.shape)



plt.figure(figsize=(20, 5))

# Original Image 1
plt.subplot(1, 4, 1)
plt.title("Image 1")
plt.imshow(image1_array, cmap='gray')
plt.axis('off')

# Warped Image 2
plt.subplot(1, 4, 2)
plt.title("Warped Image 2")
plt.imshow(warped_image2, cmap='gray')
plt.axis('off')

# Difference between Image 1 and Warped Image 2
plt.subplot(1, 4, 3)
plt.title("Difference")
plt.imshow(image1_array - warped_image2, cmap='seismic')
plt.axis('off')

# Overlay of Image 1 and Warped Image 2 in Different Colors
plt.subplot(1, 4, 4)
plt.title("Overlay with Colors")
plt.imshow(image1_array, cmap='Reds', alpha=0.5)
plt.imshow(warped_image2, cmap='Blues', alpha=0.5)
plt.axis('off')

plt.tight_layout()
plt.show()


FM_green= imtrans.filter_array_by_XY_range(claheFilterd_tiff,x_min=bounding_box[0][1],x_max=bounding_box[1][1],y_min=bounding_box[0][0],y_max=bounding_box[1][0])


tiff_image = tiff_data[2]

gausFiltert_tiff = improcv.apply_gaussian_filter(tiff_image)


mapt_tiff = improkit.map_to_0_255(gausFiltert_tiff)


claheFilterd_tiff = (improkit.apply_clahe(mapt_tiff) * 255).astype(np.uint8)
FM_red=imtrans.filter_array_by_XY_range(claheFilterd_tiff,x_min=bounding_box[0][1],x_max=bounding_box[1][1],y_min=bounding_box[0][0],y_max=bounding_box[1][0])

_,FM_green_resized = imtrans.resize_binary_images(projekt_mrc,FM_green)
_,FM_red_resized = imtrans.resize_binary_images(projekt_mrc,FM_red)


ImageVisualizer.plot_colored_images(FM_green_resized,FM_red_resized,None)

fin_transform_green=imtrans.fin_transformation(image=FM_green_resized,ref_image=projekt_mrc,shift_1=shift,scale_x=best_scale_x, scale_y=best_scale_y,shift_2=best_shift, warped_x=warped_x, warped_y=warped_y)
fin_transform_red=imtrans.fin_transformation(image=FM_red_resized,ref_image=projekt_mrc,shift_1=shift,scale_x=best_scale_x, scale_y=best_scale_y,shift_2=best_shift, warped_x=warped_x, warped_y=warped_y)

#%%
import json
import numpy as np

data = {
    "shift_1": shift,
    "scale_x": best_scale_x,
    "scale_y": best_scale_y,
    "shift_2": best_shift,
    "warped_x": warped_x,  # NumPy-Array
    "warped_y": warped_y,  
    "bounding_box": bounding_box
}


def convert_ndarray_to_list(data):
    if isinstance(data, np.ndarray):  
        return data.tolist()
    elif isinstance(data, dict): 
        return {key: convert_ndarray_to_list(value) for key, value in data.items()}
    elif isinstance(data, list):  
        return [convert_ndarray_to_list(item) for item in data]
    else: 
        return data

# Convert all arrays to JSON-compatible lists
json_compatible_data = convert_ndarray_to_list(data)

with open('parameters.json', 'w') as file:
    json.dump(json_compatible_data, file)





cv2.imwrite('fin_transform_green.png', fin_transform_green.astype(np.uint8))
cv2.imwrite('fin_transform_red.png', fin_transform_red.astype(np.uint8))
cv2.imwrite('projekt_mrc.png', improkit.map_to_0_255(projekt_mrc).astype(np.uint8))

ImageVisualizer.plot_colored_images(fin_transform_green,fin_transform_red,None,projekt_mrc,LastImage=True)


