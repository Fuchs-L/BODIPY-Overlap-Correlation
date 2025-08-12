import numpy as np
import cv2
from scipy import ndimage as ndi
from itertools import combinations
import skimage as skim 
from skimage.util import img_as_ubyte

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


class ImageProcessorCV:
    def __init__(self):
        self.data = None

    @staticmethod
    def map_to_0_255(array):
        """
        Scales an array to the range 0 to 255.

        This method takes an array of image data that may contain values in any range and scales it so that
        all values are between 0 and 255. This is particularly useful for preparing image data for 
        display or further image processing operations.
        
        :param array: A numpy array containing image data to be scaled.
        :return:  A numpy array with the same dimensions as `array`, but with values in the range 0 to 255.
        """
        min_val = np.min(array)
        max_val = np.max(array)
        scaled_array = 255 * (array - min_val) / (max_val - min_val)
        return scaled_array.astype(np.uint8)

    @staticmethod
    def filter_stack_by_z_range(stack, z_min, z_max):
        """
        Filters a 3D stack so that only the layers within the specified Z range are retained.

        This method crops the 3D stack so that only the layers within the specified Z range are retained.
        It ensures that the specified Z limits are valid.

        :param stack: The 3D stack of image data.
        :param z_min: The minimum Z layer to be retained 
        :param z_max: The maximum Z layer to be retained (exclusive).
        :return: The filtered 3D stack containing only the layers in the specified Z range.
        :raises ValueError: If the range is invalid.
        """
        if not (0 <= z_min < z_max <= stack.shape[2]):
            raise ValueError(f"Der Bereich {z_min} bis {z_max} ist ungültig für den Stack mit {stack.shape[2]} Z-Schichten.")
        
        return stack[:, :, z_min:z_max]
    
    @staticmethod
    def filter_stack_by_XY_range(stack, x_min, x_max, y_min, y_max):
        """
        Filters a 3D stack so that only the image sections within the specified XY range are retained.

        :param stack: The 3D stack of image data.
        :param x_min: The minimum x-position to be retained.
        :param x_max: The maximum x-position to be retained.
        :param y_min: The minimum y position to be retained.
        :param y_max: The maximum y position to be retained.
        :return: The filtered 3D stack containing only the image sections within the specified XY range.
        :raises ValueError: If the range is invalid or the dimensions are exceeded.
        """
        if not (0 <= x_min < x_max <= stack.shape[0]):
            raise ValueError("The X range is invalid or exceeds the dimensions.")

        if not (0 <= y_min < y_max <= stack.shape[1]):
            raise ValueError("The y range is invalid or exceeds the dimensions.")

        filtered_stack = stack[x_min:x_max, :, :]
        filtered_stack = filtered_stack[:, y_min:y_max, :]
        
        new_dimensions = filtered_stack.shape
        print(f"Filtered stack has the dimensions: {new_dimensions}")
    
        return filtered_stack  

    @staticmethod
    def apply_gaussian_filter(image, sigma=1.0):
        """
        Applies a Gaussian blur to the image.

        This method applies a Gaussian blur to the image to smooth it and reduce noise.
        The sigma value determines the standard deviation of the Gaussian filter, which affects the strength of the smoothing.
        
        :param image: A 2D Numpy array containing the image.
        :param sigma: The standard deviation value of the Gaussian filter. A higher value results in stronger smoothing.
        :return: The smoothed image as a 2D Numpy array. The stack has the dimensions
        """
        image_float = np.float32(image)
        return cv2.GaussianBlur(image_float, (0, 0), sigma)
    
    @staticmethod
    def detect_and_compute_features(image):
        """
        Uses the ORB algorithm to extract features from the image.

        This method uses the ORB algorithm (Oriented FAST and Rotated BRIEF) to extract features and descriptors from
        an image. These features can then be used for tasks such as image matching or tracking.

        :param image: A 2D Numpy array containing the image.
        :return: A tuple containing the keypoints and descriptors.
        """
        orb = cv2.ORB_create()
        keypoints, descriptors = orb.detectAndCompute(image, None)
        return keypoints, descriptors

    @staticmethod
    def apply_clahe(image, normal=False, clip_limit=0.01):
        """
        Applies CLAHE (Contrast Limited Adaptive Histogram Equalisation) to the image.

        This method improves the contrast of the image through adaptive histogram equalisation. If `normal=True`,
        the image is normalised before CLAHE is applied.

        :param image: A 2D Numpy array containing the image.
        :param normal: A Boolean value indicating whether the image should be normalised before applying CLAHE.
        :return: The image after applying CLAHE as a 2D Numpy array.
        """
        if normal:
            image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
        image_8bit = np.uint8(image)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        return clahe.apply(image_8bit)

    @staticmethod
    def invert_image(image):
        """
        Inverts the image by subtracting 255 from each pixel value.

        This method reverses the pixel values of the image so that light areas become dark and dark areas become light.

        :param image: A 2D Numpy array containing the image.
        :return: The inverted image as a 2D Numpy array.
        """
        return 255 - image

    @staticmethod
    def apply_morphological_operations(image):
        """
        Performs morphological operations on the image to remove small objects and enhance large objects.

        This method uses erosion followed by dilation to remove small noise elements and highlight larger objects.

        :param image: A 2D Numpy array containing the image.
        :return: The image after applying the morphological operations as a 2D Numpy array.
        """
        kernel = np.ones((5, 5), np.uint8)
        eroded_image = cv2.erode(image, kernel, iterations=2)
        return cv2.dilate(eroded_image, kernel, iterations=2)
    
    @staticmethod
    def erode_to_separate_segments(image, kernel_size=3, iterations=1):
        """
        Separates segments by applying erosion.

        :param image: Binary input image (2D Numpy array).
        :param kernel_size: Size of the square kernel (e.g. 3, 5, 7).
        :param iterations: Number of erosion iterations.
        :return: The image after erosion.
        """

        binary_image = (image > 0).astype(np.uint8)
        
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        
        eroded_image = cv2.erode(binary_image, kernel, iterations=iterations)
        
        return eroded_image



    @staticmethod
    def segment_stack(data):
        """
        Segments the 3D Z-stack and returns the binary stack.

        This method performs the following steps on each slice of the 3D stack:
        -Scales the image data to the range 0 to 255.
        -Applies a Gaussian filter to smooth the image.
        -Applies CLAHE to improve contrast.
        -Applies a threshold to generate a binary image.
                - Performing morphological operations to remove noise and enhance large objects.
        
        :return: A 3D Numpy array containing the binary segmentation stack.
        :raises ValueError: If there is no data to segment.
        """
        if data is None:
            raise ValueError("Keine Daten zum Segmentieren vorhanden.")
        
        binary_stack1 = []
        for z in range(data.shape[2]):
            image = data[:, :, z]
            mapt_image = ImageProcessorCV.map_to_0_255(image)
            gausfiltert_image = ImageProcessorCV.apply_gaussian_filter(mapt_image)
            clahe_image = ImageProcessorCV.apply_clahe(gausfiltert_image)
            _, binary_image = cv2.threshold(clahe_image, 50, 255, cv2.THRESH_BINARY_INV)
            morphological_filtered_image = ImageProcessorCV.apply_morphological_operations(binary_image)
            binary_stack1.append(morphological_filtered_image)
        binary_stack=np.transpose(binary_stack1, (2,1,0))
        return np.array(binary_stack)
    


class ImageProcessorScikit:
    def __init__(self):
       
        self.data = None

    @staticmethod
    def map_to_0_255(image, dtype=np.uint8):
        """
        Converts an image of any data type to an 8-bit image (uint8)
        by scaling the values to the range [0, 255].

        :param image: Input image as a NumPy array.
        :return: 8-bit image as a NumPy array (uint8).
        """
        if not isinstance(image, np.ndarray):
            raise ValueError("Das Eingabebild muss ein NumPy-Array sein.")
        
        # Check whether the values are outside the range [0, 255]
        if image.min() < 0 or image.max() > 255 or image.dtype != np.uint8:
            # Automatische Skalierung
            min_val, max_val = image.min(), image.max()
            scaled_image = 255 * (image - min_val) / (max_val - min_val)
            return scaled_image.astype(np.uint8)
        else:
            # No scaling necessary, simply convert to uint8
            return image.astype(np.uint8)

    @staticmethod
    def filter_stack_by_z_range(stack, z_min, z_max):
        """
        Filters a 3D stack so that only the layers within the specified Z range are retained.

        This method crops the 3D stack so that only the layers within the specified Z range are retained
        . It ensures that the specified Z limits are valid.

        :param stack: The 3D stack of image data.
        :param z_min: The minimum Z layer to be retained (inclusive).
        :param z_max: The maximum Z layer to be retained (exclusive).
        :return: The filtered 3D stack containing only the layers in the specified Z range.
        :raises ValueError: If the range is invalid.
        """
        if not (0 <= z_min < z_max <= stack.shape[2]):
            raise ValueError(f"The area {z_min} until {z_max} is invalid for the stack with {stack.shape[2]} Z-layers.")
        
        return stack[:, :, z_min:z_max]
    
    @staticmethod
    def filter_array_by_XY_range(array, x_min, x_max, y_min, y_max):
        """
        Filters an N-dimensional array so that only the sections within the specified XY range are retained.

        This method crops the array so that only the sections within the specified XY range are retained. 
        It ensures that the specified X and Y limits are valid.

        :param array: The N-dimensional array of image data.
        :param x_min: The minimum x-position to be retained.
        :param x_max: The maximum x-position to be retained.
        :param y_min: The minimum y-position to be retained.
        :param y_max: The maximum y position to be retained.
        :return: The filtered array containing only the sections in the specified XY range.
        :raises ValueError: If the range is invalid or the dimensions are exceeded.
        """
        if array.ndim < 2:
            raise ValueError("The array must have at least 2 dimensions.")

        array_shape = array.shape
        
        # Checking the X and Y limits
        if not (0 <= x_min < x_max <= array_shape[0]):
            raise ValueError("The x range is invalid or exceeds the dimensions.")

        if not (0 <= y_min < y_max <= array_shape[1]):
            raise ValueError("The Y range is invalid or exceeds the dimensions.")
        

        slices = [slice(None)] * array.ndim
        slices[0] = slice(x_min, x_max)
        slices[1] = slice(y_min, y_max)

        filtered_array = array[tuple(slices)]
        

        new_dimensions = filtered_array.shape
        print(f"The filtered array has the dimensions: {new_dimensions}")

        return filtered_array
    @staticmethod
    def resize_image1_to_image2(image1, image2):
        """
        Scales the TIFF image to the size of the MRC image.

        Args:
        image1 (numpy.ndarray): The TIFF image to be scaled.
        image2 (numpy.ndarray): The MRC image that serves as the reference size.

        Returns:
        numpy.ndarray: The scaled TIFF image.
        """

        target_shape = image2.shape
    
        resized_tiff_image = skim.transform.resize(image1, target_shape, anti_aliasing=True)

        return resized_tiff_image

    @staticmethod
    def apply_gaussian_filter(image, sigma=1.0):
        """
        Applies a Gaussian blur to the image.

        This method applies a Gaussian blur to the image to smooth it and reduce noise.
        The sigma value determines the standard deviation of the Gaussian filter, which affects the strength of the smoothing.

        :param image: A 2D Numpy array containing the image.
        :param sigma: The standard deviation value of the Gaussian filter. A higher value results in stronger smoothing.
        :return: The smoothed image as a 2D Numpy array.
        """
        return skim.filters.gaussian(image, sigma=sigma, mode='reflect')

    @staticmethod
    def detect_and_compute_features(image):
        """
        Uses the ORB algorithm to extract features from the image.

        This method uses the ORB algorithm (Oriented FAST and Rotated BRIEF) to extract features and descriptors from
        an image. These features can then be used for tasks such as image matching or tracking.

        :param image: A 2D Numpy array containing the image.
        :return: A tuple containing the keypoints and descriptors.
        """

        orb = skim.feature.ORB(n_keypoints=500)
        orb.detect_and_extract(image)
        keypoints = orb.keypoints
        descriptors = orb.descriptors
        return keypoints, descriptors

    @staticmethod
    def apply_clahe(image, normal=False, clip_limit=0.01):
        """
        Applies CLAHE (Contrast Limited Adaptive Histogram Equalisation) to the image.

        This method improves the contrast of the image through adaptive histogram equalisation. If `normal=True`,
        the image is normalised before CLAHE is applied.

        :param image: A 2D Numpy array containing the image.
        :param normal: A Boolean value indicating whether the image should be normalised before applying CLAHE.
        :return: The image after applying CLAHE as a 2D Numpy array.
        """
        if normal:
            image = skim.exposure.rescale_intensity(image, in_range='image', out_range=(0, 255))
        return skim.exposure.equalize_adapthist(image, clip_limit=clip_limit,)




    @staticmethod
    def invert_image(image):
        """
        Inverts the image by subtracting 255 from each pixel value.

        This method reverses the pixel values of the image so that light areas become dark and dark areas become light.

        :param image: A 2D Numpy array containing the image.
        :return: The inverted image as a 2D Numpy array.
        """
        return 255 - image

    @staticmethod
    def apply_morphological_operations(image):
        """
        Performs morphological operations on the image to remove small objects and enhance large objects.

        This method uses erosion followed by dilation to remove small noise elements and highlight larger objects.

        :param image: A 2D Numpy array containing the image.
        :return: The image after applying the morphological operations as a 2D Numpy array.
        """
        selem = skim.morphology.disk(3)
        eroded_image = skim.morphology.erosion(image, selem)
        return skim.morphology.dilation(eroded_image, selem)
    

    @staticmethod
    def apply_threshold(image, method_name):
        methods = {
            'threshold_minimum': skim.filters.threshold_minimum,
            'threshold_mean': skim.filters.threshold_mean,
            'threshold_niblack': skim.filters.threshold_niblack,
            'threshold_local': skim.filters.threshold_local,
            'threshold_li': skim.filters.threshold_li,
            'threshold_isodata': skim.filters.threshold_isodata,
            'threshold_sauvola': skim.filters.threshold_sauvola,
            'threshold_triangle': skim.filters.threshold_triangle,
            'threshold_yen': skim.filters.threshold_yen,
            'threshold_otsu': skim.filters.threshold_otsu
        }
        
        if method_name in methods:
            thresh = methods[method_name](image)
            binary = image > thresh
            return binary
        else:
            print(f"Thresholding method '{method_name}' not recognized.")
    
    @staticmethod
    def segment_stack(data):
        """
        Segments the 3D Z-stack and returns the binary stack.

        This method performs the following steps on each slice of the 3D stack:
        - Scales the image data to the range 0 to 255.
        - Applies a Gaussian filter to smooth the image.
        - Applies CLAHE to improve contrast.
        - Applies a threshold to generate a binary image.
                - Performing morphological operations to remove noise and enhance large objects.
        
        :return: A 3D Numpy array containing the binary segmentation stack.
        :raises ValueError: If there is no data to segment.
        """
        if data is None:
            raise ValueError("No data available for segmentation.")
        
        binary_stack = []
        
        for z in range(data.shape[2]):
            image = data[:, :, z]
            mapt = ImageProcessorScikit.map_to_0_255(image)
            image = img_as_ubyte(mapt)
            gausfiltert_image = skim.filters.gaussian(image, sigma=1)
            

            clahe_image = skim.exposure.equalize_adapthist(gausfiltert_image, clip_limit=0.03)
            clahe_image = img_as_ubyte(clahe_image)
            
    
            threshold_value = skim.filters.threshold_otsu(clahe_image)
            binary_image = clahe_image > threshold_value
            
     
            #cleaned_image = skim.morphology.remove_small_objects(binary_image, min_size=64)
            #cleaned_image = skim.morphology.binary_closing(cleaned_image, selem= disk(3))
            
            binary_stack.append(binary_image)
        
        return np.array(binary_stack)
    
    @staticmethod
    def apply_sobel(image):
        """
        Applies the Sobel filter to the input 2D image to detect edges.

        Args:
            image (ndarray): A 2D array representing the input image.

        Returns:
            ndarray: A 2D array of the processed image after applying the Sobel filter.
        """
        
        return skim.filters.sobel(image)

    @staticmethod
    def apply_sobel_3d(image):
        """
        Applies the Sobel filter to a 3D image to detect edges in the x, y, and z directions.

        :param image: A 3D Numpy array containing the image.
        :return: A tuple of 3 Numpy arrays containing the gradients in the x, y, and z directions.
        """
        image_float = skim.img_as_float(image)
        grad_x = skim.filters.sobel(image_float, axis=0)
        grad_y = skim.filters.sobel(image_float, axis=1)
        grad_z = skim.filters.sobel(image_float, axis=2)

        return grad_x, grad_y, grad_z
    
    
    @staticmethod
    def intensity_projection(stack, xyz=2):
        """
        This method performs a minimum projection on a 3D array (e.g. an image stack).

        Parameters:
        stack (numpy.ndarray): A 3D array containing the data on which the projection is performed.
        xyz (int): The axis along which the projection is performed. By default, this is axis 2.

                Return:
        numpy.ndarray: A 2D array representing the minimum intensity along the specified axis for each pixel in the stack.
        """
        
        return np.min(stack, axis=xyz)

    @staticmethod
    def apply_watershed_segmentation(binary_image, footprint_size=(3, 3),  connectivity_structure=None):
        """
        Performs watershed segmentation on a binary image.
        
        Parameters:
        :binary_image: np.array, binary image as input.
        :footprint_size: tuple, size of the footprint for localising the maxima (default is (3, 3)).
        :distance_metric: str, distance metric for the distance transformation (e.g. “euclidean”, “chessboard”).
        :connectivity_structure: np.array, structure for connectivity during labelling (default is None).

        Returns:
        :labels: np.array, image with the segmented labels.
        """
        # Calculating the distance transformation with adjustable distance metric
        distance = ndi.distance_transform_edt(binary_image)
        
        # Find local maxima with adjustable footprint
        footprint = np.ones(footprint_size)
        coords = skim.feature.peak_local_max(distance, footprint=footprint, labels=binary_image)
        
        mask = np.zeros(distance.shape, dtype=bool)
        mask[tuple(coords.T)] = True
        
        markers, _ = ndi.label(mask, structure=connectivity_structure)
        
    
        labels = skim.segmentation.watershed(-distance, markers, mask=binary_image)
        
        return labels

    @staticmethod
    def calculate_centroid(segment):
        """
        Calculates the centroid of a segment based on its pixel coordinates.

        Parameters:
        :segment (numpy.ndarray): A 2D array representing the segment, in which all pixels
                                of the same segment have the same value (label).

        Returns:
        :tuple: The (x, y) coordinates of the centroid.
        """
        coordinates = np.column_stack(np.where(segment))
        centroid = coordinates.mean(axis=0)
        return tuple(centroid)

    @staticmethod
    def calculate_all_centroids(labels):
        """
        Calculates the centroids for all segments in a labels array.

        Parameters:
        :labels (numpy.ndarray): A 2D array containing the different segments, where each segment has a unique ID.

        Returns:
        :dict: A dictionary where the keys are the segment IDs and the values are the centroids.
        """
        segment_ids = np.unique(labels)
        centroids = {}
        
        for segment_id in segment_ids:
            if segment_id == 0:  # Skip background (assuming background is labeled as 0)
                continue
            segment = labels == segment_id
            centroids[segment_id] = ImageProcessorScikit.calculate_centroid(segment)
        
        return centroids
    
    @staticmethod
    def calculate_centroid_distances(centroids):
        """
        Calculates the Euclidean distance between all pairs of centroids.

        Parameters:
        :centroids (dict): A dictionary where the keys are the segment IDs and the values are the centroids (x, y).

        Returns:
        :dict: A dictionary with the segment ID pairs as keys and the corresponding distances as values.
        """
        centroid_pairs = list(combinations(centroids.keys(), 2))
        distances = {}
        
        for (id1, id2) in centroid_pairs:
            centroid1 = centroids[id1]
            centroid2 = centroids[id2]
            distance = np.linalg.norm(np.array(centroid1) - np.array(centroid2))
            distances[(id1, id2)] = distance
        
        return distances
    
    @staticmethod
    def calculate_angle_between_three_points(p1, p2, p3):
        """
        Calculates the angle (in degrees) between points p1, p2 and p3, where p2 is the vertex.

        Parameters:
        :p1, p2, p3 (tuple): Coordinates of the three points (x, y).

        Returns:
        float: The angle between points p1, p2 and p3 in degrees.
        """
        
        v1 = np.array(p1) - np.array(p2)
        v2 = np.array(p3) - np.array(p2)

        
        cosine_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        
        
        angle = np.arccos(cosine_angle)
        return np.degrees(angle)

    @staticmethod
    def calculate_all_angles(centroids):
        """
        Calculates all possible angles between the centroids in triangles.

        Parameters:
        centroids (dict): A dictionary where the keys are the segment IDs and the values are the centroids (x, y).

        Returns:
        dict: A dictionary where the keys are triples of segment IDs and the values are the corresponding angles (in degrees) as a list.
        """
        centroid_triplets = list(combinations(centroids.keys(), 3))
        angles = {}
        
        for (id1, id2, id3) in centroid_triplets:
            p1, p2, p3 = centroids[id1], centroids[id2], centroids[id3]
            angle1 = ImageProcessorScikit.calculate_angle_between_three_points(p2, p1, p3)
            angle2 = ImageProcessorScikit.calculate_angle_between_three_points(p1, p2, p3)
            angle3 = ImageProcessorScikit.calculate_angle_between_three_points(p1, p3, p2)
            angles[(id1, id2, id3)] = [angle1, angle2, angle3]
        
        return angles
    

class ImageTransformer:
    @staticmethod
    def get_magnification(shape_1, shape_2, pixel_size_1, pixel_size_2):
        """
        Parameters:
        :shape_1: Tuple of the shape (height, width) of the first image.
        :shape_2: Tuple of the shape (height, width) of the second image.
        :pixel_size_1: Pixel size of the first image in nanometres.
        :pixel_size_2: Pixel size of the second image in nanometres.
        
        Returns:
        :mag_x: Magnification factor in the x-direction.
        :mag_y: Magnification factor in the y-direction.
        """
        x1 = shape_1[0] * pixel_size_1
        x2 = shape_2[0] * pixel_size_2
        y1 = shape_1[1] * pixel_size_1
        y2 = shape_2[1] * pixel_size_2
        mag_x = x1 / x2
        mag_y = y1 / y2
        return mag_x, mag_y

    @staticmethod
    def get_roiBOX(mag_x, mag_y, shape):
        """
        Calculates the region of interest (ROI) box based on magnification factors.
        
        Parameters:
        :mag_x: Magnification factor in the x-direction.
        :mag_y: Magnification factor in the y-direction.
        :shape: Tuple of the shape (height, width) of the image.
        
        Returns:
        :roiBox: Numpy array with the calculated ROI dimensions.
        """
        roiBox = np.zeros(2)
        roiBox[0] = int(shape[0] / mag_x)
        roiBox[1] = int(shape[1] / mag_y)
        return roiBox

    @staticmethod
    def filter_border_regions(binary_image):
        """
        Removes regions in a binary image that are connected to the image edge.
        
        Parameters:
        :binary_image: Binary image with segments as 1 and background as 0.
        
        Returns:
        :Binary Image: Only the segments that are not located at the edge remain.
        """
        labeled_image, num_features = measure.label(binary_image, connectivity=2, return_num=True)
        border_mask = np.zeros_like(binary_image)
        border_mask[0, :] = 1
        border_mask[-1, :] = 1
        border_mask[:, 0] = 1
        border_mask[:, -1] = 1
        border_labels = np.unique(labeled_image[border_mask == 1])
        filtered_image = np.zeros_like(binary_image)
        for region in measure.regionprops(labeled_image):
            if region.label in border_labels:
                continue
            filtered_image[labeled_image == region.label] = 1
        return filtered_image

    @staticmethod
    def filter_by_segment_size(binary_image, min_size, max_size=None):
        """
        Filters segments in a binary image based on their size.
        
        Parameters:
        :binary_image: Binary image with segments as 1 and background as 0.
        :min_size: Minimum size (in pixels) of the segments.
        :max_size: (Optional) Maximum size of the segments.
        
        Returns:
        :Binary Image: Only the segments within the specified size remain.
        """
        labeled_image, num_features = measure.label(binary_image, connectivity=2, return_num=True)
        filtered_image = np.zeros_like(binary_image)
        for region in measure.regionprops(labeled_image):
            if region.area >= min_size and (max_size is None or region.area <= max_size):
                filtered_image[labeled_image == region.label] = 1
        return filtered_image

    @staticmethod
    def get_bounding_box(image, box_size_x=250, box_size_y=250, waiting_time=1000):
        """
        Allows the user to define a bounding box by clicking in the image.
        
        Parameters:
        :image: Input image on which the bounding box is drawn.
        :box_size_x: Width of the box.
        :box_size_y: Height of the box.
        :waiting_time: Time (in milliseconds) that the drawn box is displayed.
                
                Returns:
        :bounding_box_position: Tuple with the coordinates of the upper left and lower right corners.
        """
        height, width = image.shape[:2]
        bounding_box_position = None
        color_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        def draw_bounding_box(event, x, y, flags, param):
            nonlocal bounding_box_position
            if event == cv2.EVENT_LBUTTONDOWN:
                top_left = (max(0, x - box_size_x // 2), max(0, y - box_size_y // 2))
                bottom_right = (min(width, x + box_size_x // 2), min(height, y + box_size_y // 2))
                bounding_box_position = (top_left, bottom_right)
                image_with_box = color_image.copy()
                cv2.rectangle(image_with_box, top_left, bottom_right, (0, 0, 255), 2)
                cv2.imshow("Image", image_with_box)
                cv2.waitKey(waiting_time)
                cv2.destroyAllWindows()

        cv2.namedWindow("Image", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Image", width, height)
        cv2.setMouseCallback("Image", draw_bounding_box)
        cv2.imshow("Image", color_image)
        cv2.waitKey(0)
        return bounding_box_position

    @staticmethod
    def filter_array_by_XY_range(array, x_min, x_max, y_min, y_max):
        """
        Cuts an array based on the specified x and y ranges.
        
        Parameters:
        :array: Input array (at least 2D).
        :x_min, x_max: Range in the x direction.
        :y_min, y_max: Range in the y direction.
        
        Returns:
        :Subarray: Cut array based on the specified boundaries.
        """
        if array.ndim < 2:
            raise ValueError("Array must be at least 2D.")
        slices = [slice(None)] * array.ndim
        slices[0] = slice(x_min, x_max)
        slices[1] = slice(y_min, y_max)
        return array[tuple(slices)]

    @staticmethod
    def scale_and_crop(image, scale_x, scale_y, target_shape):
        """
        Skaliert ein Bild und schneidet es auf die Zielgröße zu, oder polstert es bei Bedarf.
        
        Parameters:
        :image: Das Eingabebild als NumPy-Array.
        :scale_x: Der Skalierungsfaktor in x-Richtung.
        :scale_y: Der Skalierungsfaktor in y-Richtung.
        :target_shape: Tuple der Zielgröße (Höhe, Breite).
        
        Returns:
        :Das skaliert und zugeschnittene oder gepolsterte Bild.
        """
        # Scale image
        scaled_shape = (
            int(image.shape[0] * scale_y),  
            int(image.shape[1] * scale_x)   
        )
        scaled_image = resize(image, scaled_shape, mode='constant', anti_aliasing=True, preserve_range=True)

        
        target_height, target_width = target_shape

        # Calculation of the start and end coordinates for cropping
        start_y = max(0, (scaled_image.shape[0] - target_height) // 2)
        start_x = max(0, (scaled_image.shape[1] - target_width) // 2)
        end_y = start_y + target_height
        end_x = start_x + target_width

        # Cropping the image to the target size
        cropped_image = scaled_image[start_y:end_y, start_x:end_x]

        # If the image is smaller than the target size, we pad it up.
        if cropped_image.shape[0] < target_height or cropped_image.shape[1] < target_width:
            padding_y = target_height - cropped_image.shape[0]
            padding_x = target_width - cropped_image.shape[1]
            cropped_image = np.pad(
                cropped_image,
                ((padding_y // 2, padding_y - padding_y // 2), (padding_x // 2, padding_x - padding_x // 2)),
                mode='constant',
                constant_values=0
            )

        cropped_image = cropped_image.astype(image.dtype)

        return cropped_image

    @staticmethod
    def normalize_image(image):
        """
        Normalises an image to the range [0, 1] if it is not already normalised.
        
        Parameters:
        :image: Input image as a NumPy array.
        
        Returns:
        :Normalised image in the range [0, 1].
        """
        if image.max() > 1.0:  
            return image / 255.0  
        return image 
    

    def resize_binary_images(image1, image2):
        """
        Resizes two binary images to the same shape if they are not already equal in size.

        Parameters:
        - image1: First input image as a NumPy array.
        - image2: Second input image as a NumPy array.

        Returns:
        - image1_resized: Resized version of the first image.
        - image2_resized: Resized version of the second image.
        
        Notes:
        - If the images are not the same size, they are resized to the maximum width and height of the two images.
        - `anti_aliasing` is set to False to avoid unnecessary smoothing for binary data.
        - `preserve_range=True` ensures that the pixel values (0 and 1) remain unchanged during resizing.
        """

        if image1.shape != image2.shape:
            new_shape = (
                max(image1.shape[0], image2.shape[0]),
                max(image1.shape[1], image2.shape[1])
            )
            #  Resizing with preserve_range=True, as this is binary data
            image1_resized = transform.resize(image1, new_shape, anti_aliasing=False, preserve_range=True)
            image2_resized = transform.resize(image2, new_shape, anti_aliasing=False, preserve_range=True)
        else:
            # If the images are already the same size, the original shape is retained.
            image1_resized = image1
            image2_resized = image2

        return image1_resized, image2_resized

    def fin_transformation(image, ref_image,shift_1,scale_x, scale_y, shift_2,warped_y, warped_x):
        """
        Applies a series of transformations to an image, including shifting, scaling, and warping.

        Parameters:
        :image: Input image as a NumPy array.
        :ref_image: Reference image to determine the target shape after scaling and cropping.
        :shift_1: Tuple specifying the (y, x) shift to apply to the image.
        :scale_x: Scaling factor in the x-direction.
        :scale_y: Scaling factor in the y-direction.
        :shift_2: Tuple specifying an additional (y, x) pixel shift using the roll operation.
        :warped_y: Array defining the y-coordinates for the warping transformation.
        :warped_x: Array defining the x-coordinates for the warping transformation.

        Returns:
        :warped_image: The transformed and warped version of the input image.
        """
        
        image_shifted = nd_shift(image, shift=shift_1)
        adjusted_image1 = ImageTransformer.scale_and_crop(image_shifted, scale_x,scale_y, ref_image.shape)
        adjusted_image2 = np.roll(adjusted_image1, shift=(shift_2[0], shift_2[1]), axis=(1, 0))
        warped_image = map_coordinates(adjusted_image2, [warped_y.ravel(), warped_x.ravel()], order=1).reshape(adjusted_image2.shape)
        return warped_image








class ImageOverlapProcessor:

    @staticmethod
    def calculate_cost_uni(image1, image2):
        """Calculate the number of unique connections between segments of two images."""
        
        
        
        # Find the overlapping areas between the two images
        overlap = np.logical_and(image1, image2)
        overlapping_area = np.sum(overlap)

        # Label each segment in both images separately
        labeled_image1, num_labels1 = label(image1)
        labeled_image2, num_labels2 = label(image2)

        # Find all overlapping segments
        overlap_labels1 = labeled_image1[overlap > 0]
        overlap_labels2 = labeled_image2[overlap > 0]

        # Create a set of unique connections between segments
        unique_connections = set()
        for label1, label2 in zip(overlap_labels1, overlap_labels2):
            if label1 > 0 and label2 > 0:
                unique_connections.add((label1, label2))

        # Count the number of unique segments in the overlap
        num_unique_segments = len(set([pair[0] for pair in unique_connections]))

        return num_unique_segments, overlapping_area
    
    @staticmethod
    def optimize_alignment(
        image1, image2, x_min, x_max, y_min, y_max, 
        scale_range_x=(0.8, 1.2), scale_range_y=(0.8, 1.2), 
        scale_steps=5, debug=False
    ):
        """Optimize alignment between two images by scaling and shifting."""
        best_cost = 0
        best_shift = (0, 0)
        best_scale_x = 1.0
        best_scale_y = 1.0
        best_overlapping_area = 0
        
        debug_results = []  # Array to store results if debug is enabled

        scale_factors_x = np.linspace(scale_range_x[0], scale_range_x[1], scale_steps)
        scale_factors_y = np.linspace(scale_range_y[0], scale_range_y[1], scale_steps)

        for scale_x in scale_factors_x:
            for scale_y in scale_factors_y:
            
                scaled_cropped_image2 = ImageTransformer.scale_and_crop(image2, scale_x, scale_y, image1.shape)

                for x_shift in range(x_min, x_max + 1):
                    for y_shift in range(y_min, y_max + 1):
                        shifted_image2 = np.roll(scaled_cropped_image2, shift=(x_shift, y_shift), axis=(1, 0))
                        cost, overlapping_area = ImageOverlapProcessor.calculate_cost_uni(image1, shifted_image2)
                        
                        if cost > best_cost or (cost == best_cost and overlapping_area > best_overlapping_area):
                            best_cost = cost
                            best_shift = (x_shift, y_shift)
                            best_scale_x = scale_x
                            best_scale_y = scale_y
                            best_overlapping_area = overlapping_area
                            shifted_image21=shifted_image2
                            print(f"New best {best_cost}")


        return best_cost, best_shift, best_scale_x, best_scale_y, best_overlapping_area,shifted_image21

    @staticmethod
    def find_unique_shared_centers(image1, image2):
        """
        Finds unique shared centers between two binary images by identifying overlapping components.
        
        Parameters:
        :image1: NumPy array representing the first binary image.
        :image2: NumPy array representing the second binary image.
        
        Returns:
        :A list of tuples, where each tuple contains the coordinates of matching centers of mass from both images.
        """
     
        labeled_image1, num_features1 = label(image1 > 0.5)  # Label all components in image1 with a threshold of 0.5
        labeled_image2, num_features2 = label(image2 > 0.5)  # Label all components in image2 with a threshold of 0.5

   
        centers1 = [
            center_of_mass(image1, labeled_image1, label1)  # Calculate center of mass for each labeled component in image1
            for label1 in range(1, num_features1 + 1)
        ]
        centers2 = [
            center_of_mass(image2, labeled_image2, label2)  # Calculate center of mass for each labeled component in image2
            for label2 in range(1, num_features2 + 1)
        ]

        centers1 = np.array(centers1)
        centers2 = np.array(centers2)

        # Initialize lists to store the results and a set to track matched pairs
        unique_shared_centers = []
        merged_centers1 = []
        merged_centers2 = []
        matched_pairs = set()

        # Check overlaps from image1 to image2
        for label1 in range(1, num_features1 + 1):
            mask1 = labeled_image1 == label1  # Create a mask for the current label in image1
            overlapping_labels = np.unique(labeled_image2[mask1])  # Find labels in image2 that overlap with the mask
            overlapping_labels = overlapping_labels[overlapping_labels > 0]  # Exclude background (label 0)

            if len(overlapping_labels) > 1:
                # If multiple centers in image2 match one in image1, calculate their new centroid
                centers_to_merge = [
                    center_of_mass(image2, labeled_image2, label2)  # Get centers of mass for all overlapping labels
                    for label2 in overlapping_labels
                ]
                merged_center = np.mean(centers_to_merge, axis=0)  # Calculate the mean center of mass
                merged_centers2.append(merged_center)  # Add the merged center to the list for image2
                merged_centers1.append(center_of_mass(image1, labeled_image1, label1))  # Add the center from image1
                matched_pairs.add((label1, tuple(overlapping_labels)))  # Track the matched pair
            elif len(overlapping_labels) == 1:
                # If only one center matches, use it directly
                if (label1, overlapping_labels[0]) not in matched_pairs:
                    merged_centers1.append(center_of_mass(image1, labeled_image1, label1))  # Add the center from image1
                    merged_centers2.append(center_of_mass(image2, labeled_image2, overlapping_labels[0]))  # Add the center from image2
                    matched_pairs.add((label1, overlapping_labels[0]))  # Track the matched pair

        # Check overlaps from image2 to image1
        for label2 in range(1, num_features2 + 1):
            mask2 = labeled_image2 == label2  # Create a mask for the current label in image2
            overlapping_labels = np.unique(labeled_image1[mask2])  # Find labels in image1 that overlap with the mask
            overlapping_labels = overlapping_labels[overlapping_labels > 0]  # Exclude background (label 0)

            if len(overlapping_labels) > 1:
                # If multiple centers in image1 match one in image2, calculate their new centroid
                centers_to_merge = [
                    center_of_mass(image1, labeled_image1, label1)  # Get centers of mass for all overlapping labels
                    for label1 in overlapping_labels
                ]
                merged_center = np.mean(centers_to_merge, axis=0)  # Calculate the mean center of mass
                if (tuple(overlapping_labels), label2) not in matched_pairs:
                    merged_centers1.append(merged_center)  # Add the merged center to the list for image1
                    merged_centers2.append(center_of_mass(image2, labeled_image2, label2))  # Add the center from image2
                    matched_pairs.add((tuple(overlapping_labels), label2))  # Track the matched pair
            elif len(overlapping_labels) == 1:
                # If only one center matches, use it directly
                if (overlapping_labels[0], label2) not in matched_pairs:
                    merged_centers1.append(center_of_mass(image1, labeled_image1, overlapping_labels[0]))  # Add the center from image1
                    merged_centers2.append(center_of_mass(image2, labeled_image2, label2))  # Add the center from image2
                    matched_pairs.add((overlapping_labels[0], label2))  # Track the matched pair

        # Remove duplicate connections to ensure one-to-one correspondence
        final_merged_centers1 = []
        final_merged_centers2 = []
        used_labels1 = set()  # Track labels from image1 that have already been used
        used_labels2 = set()  # Track labels from image2 that have already been used

        for c1, c2 in zip(merged_centers1, merged_centers2):
            label1 = tuple(c1)  # Convert the center to a tuple to use it in a set
            label2 = tuple(c2)  # Convert the center to a tuple to use it in a set
            if label1 not in used_labels1 and label2 not in used_labels2:
                final_merged_centers1.append(c1)  # Add the unique center from image1
                final_merged_centers2.append(c2)  # Add the unique center from image2
                used_labels1.add(label1)  # Mark the label from image1 as used
                used_labels2.add(label2)  # Mark the label from image2 as used

        # Create a list of unique shared centers as pairs of coordinates
        unique_shared_centers = list(zip(final_merged_centers1, final_merged_centers2))

        return unique_shared_centers  
