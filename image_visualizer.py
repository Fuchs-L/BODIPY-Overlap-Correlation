import numpy as np
import cv2
import mrcfile
import tifffile
import matplotlib.pyplot as plt



class ImageVisualizer:
    @staticmethod
    def show_image(image, title='', cmap='gray',LastImage= False):
        """
        Displays an image using Matplotlib.

        Parameters:
        :image: 2D or 3D NumPy array representing the image to display.
        :title: String representing the title of the plot (default: an empty string).
        :cmap: Colormap used for displaying the image (default: 'gray').
        :LastImage: Boolean indicating whether to display the plot (default: False).

        Returns:
        :None: Displays the plot if `LastImage` is set to True.

        Notes:
        :The function displays the image without axes.
        :The colormap can be customized to display grayscale, color, or other formats.
        :`plt.show()` is called only when `LastImage` is True, which allows for displaying the plot immediately.
        """
        
        plt.figure(figsize=(8, 8))
        plt.imshow(image, cmap=cmap)
        plt.title(title)
        plt.axis('off')
        if(LastImage):
            plt.show()

    def plot_segment_centroids(image, centroids,LastImage= False):
        """
        Plots the centroids of all segments on an image.

        Parameters:
        :image: 2D NumPy array representing the segmented image.
        :centroids: Dictionary where keys are segment IDs and values are centroid coordinates (x, y).
        :LastImage: Boolean indicating whether to display the plot (default: False).

        Returns:
        :None: Displays the plot if `LastImage` is set to True.

        """

        plt.figure(figsize=(10, 10))
        plt.imshow(image, cmap='nipy_spectral')
        for segment_id, centroid in centroids.items():
            plt.scatter(centroid[1], centroid[0], color='red', marker='x', s=100)  # Zentroid as red Kreuz
            plt.text(centroid[1] + 6, centroid[0], str(segment_id), color='yellow', fontsize=12, ha='center', va='center')  # Segment-ID
        plt.title('Centroid of the segments', fontsize=16)
        plt.axis('off')
        if(LastImage):
            plt.show()

    @staticmethod
    def plot_segment_centroids_with_distances(labels, centroids, distances,LastImage= False):
        """
        Plots the centroids of all segments on an image and displays the distances between them.

        Parameters:
        :labels: 2D NumPy array containing segment IDs, where each segment has a unique ID.
        :centroids: Dictionary where keys are segment IDs and values are centroid coordinates (x, y).
        :distances: Dictionary where keys are tuples of segment ID pairs, and values are the distances between the centroids.
        :LastImage: Boolean indicating whether to display the plot (default: False).

        Returns:
        :None: Displays the plot if `LastImage` is set to True.


        """
        plt.figure(figsize=(10, 10))
        plt.imshow(labels, cmap='nipy_spectral')
        
        for segment_id, centroid in centroids.items():
            plt.scatter(centroid[1], centroid[0], color='red', marker='x', s=100)
            plt.text(centroid[1] + 6, centroid[0], str(segment_id), color='yellow', fontsize=12, ha='center', va='center')
        
        for (id1, id2), distance in distances.items():
            centroid1 = centroids[id1]
            centroid2 = centroids[id2]
            mid_point = (np.array(centroid1) + np.array(centroid2)) / 2
            plt.plot([centroid1[1], centroid2[1]], [centroid1[0], centroid2[0]], 'w-', lw=1)  # Linie zwischen Zentroiden
            plt.text(mid_point[1], mid_point[0], f'{distance:.2f}', color='white', fontsize=8, ha='center')

        plt.title('Centroid of segments with distance', fontsize=16)
        plt.axis('off')
        if(LastImage):
            plt.show()

    @staticmethod
    def overlay_images(original, overlay, alpha=0.5):
        """
        Overlays two images with a specified transparency (alpha) and returns the combined image.

        Parameters:
        :original: First input image as a NumPy array.
        :overlay: Second input image to overlay on the original image as a NumPy array.
        :alpha: Transparency level for the overlay image (default: 0.5). 
                A higher value makes the overlay more visible.

        Returns:
        :combined_image: The resulting image after overlaying.

        Notes:
        :The function uses `cv2.addWeighted` to blend the images.
        :If the images have different dimensions, a `ValueError` is raised.
        """

        if original.shape != overlay.shape:
            raise ValueError("Die Dimensionen der Bilder stimmen nicht überein.")
        return cv2.addWeighted(original, 1, overlay, alpha, 0)

    @staticmethod
    def plot_3d_stack(stack, azim=-60, elev=30, cmap='gray', LastImage=False):
        """
        Visualizes a 3D Z-stack with matplotlib and allows customization of the viewing angle and colormap.

        Parameters:
        :stack: 3D NumPy array representing the Z-stack of images.
        :azim: Azimuthal viewing angle for the 3D plot (default: -60 degrees).
        :elev: Elevation viewing angle for the 3D plot (default: 30 degrees).
        :cmap: Colormap used to display the Z-stack (default: 'gray').
        :LastImage: Boolean indicating whether to display the plot (default: False).

        Returns:
        :None: Displays the 3D scatter plot if `LastImage` is set to True.
        """

        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='3d')
        x, y, z = np.indices(stack.shape)
        x = x.flatten()
        y = y.flatten()
        z = z.flatten()
        values = stack.flatten()
        mask = values > 0
        x = x[mask]
        y = y[mask]
        z = z[mask]
        values = values[mask]
        scatter = ax.scatter(x, y, z, c=values, cmap=cmap, marker='o')
        ax.view_init(elev=elev, azim=azim)
        if(LastImage):
            plt.show()

    @staticmethod
    def plot_3d_stack_scaled(stack, segment_labels, azim=-60, elev=30, cmap='tab20',LastImage=False):
        """
        Visualizes a 3D Z-stack, where each segment is displayed in a different color, and the axis scales are adjusted.

        Parameters:
        :stack: 3D NumPy array representing the Z-stack of images.
        :segment_labels: 3D NumPy array with the same shape as `stack`, containing integer labels for each segment.
        :azim: Azimuthal viewing angle for the 3D plot (default: -60 degrees).
        :elev: Elevation viewing angle for the 3D plot (default: 30 degrees).
        :cmap: Colormap used for coloring the segments (default: 'tab20').
        :LastImage: Boolean indicating whether to display the image (default: False).

        Returns:
        : None: Displays the 3D scatter plot if `LastImage` is set to True.

        Notes:
        :The function flattens the 3D arrays for `x`, `y`, and `z` coordinates as well as the segment labels.
        :Only non-zero values in the `stack` are plotted to highlight relevant segments.
        :The scatter plot shows each segment in a unique color based on its label.
        :The viewing angles `elev` and `azim` allow control over the perspective of the 3D plot.
        """

        fig = plt.figure(figsize=(12, 12))
        ax = fig.add_subplot(111, projection='3d')
        x, y, z = np.indices(stack.shape)
        x = x.flatten()
        y = y.flatten()
        z = z.flatten()
        values = stack.flatten()
        labels = segment_labels.flatten()
        mask = values > 0
        x = x[mask]
        y = y[mask]
        z = z[mask]
        values = values[mask]
        labels = labels[mask]
        scatter = ax.scatter(x, y, z, c=labels, cmap=cmap, marker='o')
        ax.view_init(elev=elev, azim=azim)
        if(LastImage):
            plt.show()
    
    @staticmethod
    def plot_colored_images(image_green=None, image_red=None, image_blue=None, projection_image=None, alpha=0.5, LastImage=False):
        """
        Plots an RGB image with optional red, green, blue, and projection channels.

        Parameters:
        :image_green: Green channel image as a NumPy array (optional).
        :image_red: Red channel image as a NumPy array (optional).
        :image_blue: Blue channel image as a NumPy array (optional).
        :projection_image: Grayscale projection image to display as a background (optional).
        :alpha: Transparency value for the RGB overlay (default: 0.5).
        :LastImage: Boolean indicating whether to display the plot (default: False).

        Returns:
        :None: Displays the combined image using Matplotlib.

        Notes:
        :The function creates an R<GBA image (RGB with an alpha channel) for overlay visualization.
        :Each color channel is normalized to the range [0, 1] based on its maximum value (if greater than zero).
        :The alpha channel controls the transparency of the RGB overlay.
        :If a `projection_image` is provided, it is displayed as a grayscale background with full opacity.
        :If none of the image channels (`image_red`, `image_green`, `image_blue`, `projection_image`) are provided, a `ValueError` is raised.
        :`plt.show()` is called only when `LastImage` is True, allowing for deferred plotting if needed.
        """


        shape = None
        for img in [image_green, image_red, image_blue, projection_image]:
            if img is not None:
                shape = img.shape
                break

        if shape is None:
            raise ValueError("At least one image must be available")

        # Create an RGB image based on the existing channels
        rgb_image = np.zeros((shape[0], shape[1], 4))  # Add alpha channel
        if image_red is not None:
            rgb_image[..., 0] = image_red / np.max(image_red) if np.max(image_red) > 0 else image_red
        if image_green is not None:
            rgb_image[..., 1] = image_green / np.max(image_green) if np.max(image_green) > 0 else image_green
        if image_blue is not None:
            rgb_image[..., 2] = image_blue / np.max(image_blue) if np.max(image_blue) > 0 else image_blue
        
        # Set the alpha channel based on which color channels are present
        rgb_image[..., 3] = alpha if (image_red is not None or image_green is not None or image_blue is not None) else 1.0

        # Display the RGB image with the projection underneath
        if projection_image is not None:
            plt.imshow(projection_image, cmap='gray', alpha=1.0)
        plt.imshow(rgb_image)
        plt.axis('off')
        if(LastImage):
            plt.show()

    @staticmethod
    def visualize_overlay_with_connections(image1, adjusted_image2, connections,LastImage=False):
        """
        Visualizes the overlay of two binary images with connection lines between corresponding centers.

        Parameters:
        :image1: First binary image as a NumPy array.
        :adjusted_image2: Second binary image (adjusted version) as a NumPy array.
        :connections: List of tuples containing pairs of center points (center1, center2).
                    Each center is represented as a tuple (y, x) of coordinates.
        :LastImage: Boolean indicating whether to display the plot (default: False).

        Returns:
        :None: Displays the overlay with connections using Matplotlib.

        Notes:
        :The overlay image is created by taking the element-wise maximum of `image1` and `adjusted_image2`.
        :Red points ('ro') indicate the centers from `image1`.
        :Blue points ('bo') indicate the centers from `adjusted_image2`.
        :Green lines ('g-') connect the corresponding centers between the two images.
        :The legend explains the color coding for the centers and the connection lines.
        :`plt.show()` is called only when `LastImage` is set to True, allowing for deferred visualization.
        """


        overlay = np.maximum(image1, adjusted_image2)  # Combine images for visualization
        

        plt.figure(figsize=(8, 8))
        plt.imshow(overlay, cmap='gray')
        plt.title("Overlay of Images with Connections")
        
        for center1, center2 in connections:
            # Mark centers in the overlay
            plt.plot(center1[1], center1[0], 'ro', markersize=5, label='Center Image 1')  # Image 1: Red points
            plt.plot(center2[1], center2[0], 'bo', markersize=5, label='Center Image 2')  # Image 2: Blue points
            
            # Draw connection lines between centers
            plt.plot([center1[1], center2[1]], [center1[0], center2[0]], 'g-', linewidth=0.5, alpha=0.7)
        
        # Add legend
        handles = [plt.Line2D([0], [0], color='red', marker='o', markersize=5, linestyle='None', label='Center Image 1'),
                plt.Line2D([0], [0], color='blue', marker='o', markersize=5, linestyle='None', label='Center Image 2'),
                plt.Line2D([0], [0], color='green', linestyle='-', linewidth=1, label='Connection Line')]
        plt.legend(handles=handles, loc='upper right')
        
        plt.axis('off')
        if(LastImage):
            plt.show()

    @staticmethod
    def visualize_colored_overlay_with_connections(image1, adjusted_image2, connections, LastImage=False):
        """
        Visualizes a colored overlay of two binary images with connection lines between corresponding centers.

        Parameters:
        :image1: First binary image as a NumPy array.
        :adjusted_image2: Second binary image (adjusted version) as a NumPy array.
        :connections: List of tuples containing pairs of center points (center1, center2).
                    Each center is represented as a tuple (y, x) of coordinates.
        :LastImage: Boolean indicating whether to display the plot (default: False).

        Returns:
        :None: Displays the colored overlay with connections using Matplotlib.

        Notes:
        :`image1` is visualized in red and `adjusted_image2` in blue to differentiate between the two images.
        :The images are normalized to the range [0, 1] to maintain consistent color intensities.
        :Red 'x' markers (`ro`) indicate the centroids from `image1`.
        :Blue 'x' markers (`bo`) indicate the centroids from `adjusted_image2`.
        :Green lines (`g-`) connect corresponding pairs of centroids between the two images.
        :The combined overlay image is clipped to ensure RGB values remain within the valid range [0, 1].
        :`plt.show()` is only called if `LastImage` is True, allowing for deferred visualization.
        """

        # Normalize images for visualization
        image1_normalized = (image1 / np.max(image1)) if np.max(image1) > 0 else image1
        adjusted_image2_normalized = (adjusted_image2 / np.max(adjusted_image2)) if np.max(adjusted_image2) > 0 else adjusted_image2

        # Create colored versions of the images
        overlay_red = np.zeros((image1.shape[0], image1.shape[1], 3))  # Red for Image 1
        overlay_red[:, :, 0] = image1_normalized  # Red channel only

        overlay_blue = np.zeros((image1.shape[0], image1.shape[1], 3))  # Blue for Image 2
        overlay_blue[:, :, 2] = adjusted_image2_normalized  # Blue channel only

        # Combine the images into a single overlay
        combined_overlay = np.clip(overlay_red + overlay_blue, 0, 1)  # Ensure values stay within [0, 1]

        # Create the plot
        plt.figure(figsize=(8, 8))
        plt.imshow(combined_overlay)
        plt.title("Colored Overlay of Images with Connections")
        
        for center1, center2 in connections:
            # Mark centers in the overlay
            plt.plot(center1[1], center1[0], 'ro', markersize=5, label='Center Image 1')  # Image 1: Red points
            plt.plot(center2[1], center2[0], 'bo', markersize=5, label='Center Image 2')  # Image 2: Blue points
            
            # Draw connection lines between centers
            plt.plot([center1[1], center2[1]], [center1[0], center2[0]], 'g-', linewidth=0.5, alpha=0.7)
        
        # Add legend
        handles = [plt.Line2D([0], [0], color='red', marker='o', markersize=5, linestyle='None', label='Center Image 1'),
                plt.Line2D([0], [0], color='blue', marker='o', markersize=5, linestyle='None', label='Center Image 2'),
                plt.Line2D([0], [0], color='green', linestyle='-', linewidth=1, label='Connection Line')]
        plt.legend(handles=handles, loc='upper right')
        
        plt.axis('off')
        if(LastImage):
            plt.show()
