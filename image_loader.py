
import mrcfile
import tifffile
import numpy as np


class ImageLoader:
    def __init__(self):
        self.data = None
        self.dimensions = None
        self.header = None

    def load_tiff_data(self, file_path):
        """
        Loads TIFF data from a file and returns the data and its dimensions.
        """
        try:
            self.data = tifffile.imread(file_path)
            self.dimensions = self.data.shape
            print(f"Data dimensions: {self.dimensions}")
            return self.data, self.dimensions
        except FileNotFoundError:
            print(f"File not found: {file_path}")
            raise
        except Exception as e:
            print(f"Error loading file: {e}")
            raise

    def load_mrc_data(self, file_path):
        """
        Loads MRC data from a file and returns the transposed data and its dimensions.
        """
        try:
            with mrcfile.open(file_path, permissive=True) as mrc:
                self.data = mrc.data
                self.data_trans = np.transpose(self.data, (0, 2, 1))
                self.header = mrc.header
                print("Header-Informationen:", mrc.header)
            self.dimensions = self.data_trans.shape
            print(f"Data dimensions: {self.dimensions}")
            height, width, z_stack_size = self.dimensions
            print(f"Number of images in the Z-stack: {z_stack_size}")
            print(f"image dimensions: {height} x {width}")
            return self.data_trans, self.dimensions, mrc
        except FileNotFoundError:
            print(f"File not found: {file_path}")
            raise
        except Exception as e:
            print(f"Error loading file: {e}")
            raise