import numpy as np
import matplotlib.pyplot as plt
import cv2
import math

def convolution_2D(arr, kernel, border_type):
    """
    Calculate the 2D convolution kernel*arr
    :param arr: numpy.array(float), input array
    :param kernel: numpy.array(float), convolution kernel of nxn size (only odd dimensions are allowed)
    :param border_type: int, padding method (OpenCV)
    :return:
    conv_arr: numpy.array(float), convolution output
    """
    padding_x = int((kernel.shape[0]-1)/2)
    padding_y = int((kernel.shape[1]-1)/2)
    height = arr.shape[0]
    width = arr.shape[1]
    channels = 3 if len(arr.shape) == 3 else 1
    _is_color = len(arr.shape) == 3
    arr = cv2.copyMakeBorder(arr,padding_x,padding_x,padding_y,padding_y,border_type)
    # Flatten kernel
    kernel_flipped = np.flip(kernel, axis=(0, 1))
    kernel_flat = kernel_flipped.reshape(1,kernel.shape[0]*kernel.shape[1])
    new_height = height + 2*padding_x - kernel.shape[0] +1
    new_width = width + 2*padding_y - kernel.shape[1] +1
    if _is_color:
        image_flat = np.zeros(shape=(kernel.shape[0]*kernel.shape[1],new_width*new_height,channels),dtype=np.float32)
    else:
        image_flat = np.zeros(shape=(kernel.shape[0]*kernel.shape[1],new_width*new_height),dtype=np.float32)
    # Flatten image based on kernel size
    column_index = 0
    for i in range(0,new_height):
        for j in range(0,new_width):
            for channel in range(channels):
                if _is_color:
                    image_flat[:, column_index, channel] = arr[i:i+kernel.shape[0] , j:j+kernel.shape[1], channel].reshape(kernel.shape[0]*kernel.shape[1])
                else:
                    image_flat[:, column_index] = arr[i:i+kernel.shape[0] , j:j+kernel.shape[1]].reshape(kernel.shape[0]*kernel.shape[1])
            column_index += 1
    # Convolution
    conv_arr = np.zeros((new_height,new_width,channels),dtype=np.float32)
    for channel in range(channels):
        if _is_color:
            conv_arr[:,:,channel] = np.dot(kernel_flat,image_flat[:,:,channel]).reshape(new_height,new_width)
        else:
            conv_arr = np.dot(kernel_flat,image_flat).reshape(new_height,new_width)
            
    # conv_arr = conv_arr.astype(np.uint8)

    return conv_arr
    
def create_gaussian_kernel(size, sigma):
    """
    Create a gaussian kernel of size nxn
    :param size: int, size of the kernel
    :param sigma: float, standard deviation of the kernel
    :return:
    kernel: numpy.array(float), gaussian kernel of size nxn
    """
    kernel = np.zeros((size, size), dtype=np.float32)
    for i in range(size):
        for j in range(size):
            kernel[i, j] =  (1/(2*math.pi*sigma**2)) * (np.exp(-((i-size//2)**2 + (j-size//2)**2) / (2 * sigma**2)))
    return kernel/np.sum(kernel)

def sobel_x(arr):
    """
    Create a Sobel x kernel and convolve given image with it
    :param arr: numpy.array(float), input image
    :return:
    conv_arr: numpy.array(float), x gradient of input image
    """
    sobel_x = np.array([[1,0,-1],
                        [2,0,-2],
                        [1,0,-1]])
    conv_arr = convolution_2D(arr, sobel_x, cv2.BORDER_REPLICATE)
    max_val = np.max(np.abs(conv_arr))
    if max_val != 0:
        conv_arr = conv_arr / max_val
    return conv_arr

def sobel_y(arr):
    """
    Create a Sobel y kernel and convolve given image with it
    :param arr: numpy.array(float), input image
    :return:
    conv_arr: numpy.array(float), y gradient of input image
    """
    sobel_y = np.array([[1,2,1],
                        [0,0,0],
                        [-1,-2,-1]])
    conv_arr = convolution_2D(arr, sobel_y, cv2.BORDER_REPLICATE)
    max_val = np.max(np.abs(conv_arr))
    if max_val != 0:
        conv_arr = conv_arr / max_val
    return conv_arr

def gradient_magnitude_direction(gradient_x, gradient_y):
    """
    Calculate the magnitude and direction of the gradient
    :param gradient_x: numpy.array(float), x gradient of input image
    :param gradient_y: numpy.array(float), y gradient of input image
    :return:
    magnitude: numpy.array(float), magnitude of the gradient
    direction: numpy.array(float), direction of the gradient
    """
    magnitude = np.sqrt(gradient_x**2 + gradient_y**2)
    # Normalize magnitude in range [0, 1]
    magnitude = magnitude / np.max(magnitude)
    direction = np.arctan2(gradient_y, gradient_x)
    # Convert direction to Degrees
    direction = np.degrees(direction)
    
    return magnitude, direction

def non_maximum_suppression(arr_mag, arr_dir):
    """
    Find all local maxima along image gradient direction
    :param arr_mag: numpy.array(float), input image gradient magnitude
    :param arr_dir: numpy.array(float), input image gradient direction
    :return:
    arr_local_maxima: numpy.array(float)
    """
    height, width = arr_mag.shape
    # Bin angle to 8 priciple directions
    arr_dir = (arr_dir + 22.5) // 45
    arr_local_maxima = np.zeros((height,width),dtype=np.float32)
    
    for i in range(0,height):
        for j in range(0,width):
            bin = arr_dir[i,j]
            if bin == 0 or bin == 4 or bin == -4:
                left, right = arr_mag[i , (j-1 if j>0 else 0)] , arr_mag[i , (j+1 if j<width-1 else j)]
            elif bin == 1 or bin == -3:
                left, right = arr_mag[(i-1 if i>0 else 0) , (j-1 if j>0 else 0)] , arr_mag[(i+1 if i<height-1 else i) , (j+1 if j<width-1 else j)]
            elif bin == 2 or bin == -2:
                left, right = arr_mag[(i-1 if i>0 else 0) , j] , arr_mag[(i+1 if i<height-1 else i) , j]
            elif bin == 3 or bin == -1:
                left, right = arr_mag[(i+1 if i<height-1 else i) , (j-1 if j>0 else 0)] , arr_mag[(i-1 if i>0 else 0) , (j+1 if j<width-1 else j)]
                
            if arr_mag[i,j] > left and arr_mag[i,j] > right:
                arr_local_maxima[i,j] = arr_mag[i,j]
            else:
                arr_local_maxima[i,j] = 0
    return arr_local_maxima

def hysteresis_thresholding(arr, low_ratio, high_ratio):
    """
    Use the low and high ratios to threshold the non-maximum suppression image and then link
    non-weak edges
    :param arr: numpy.array(float), input non-maximum suppression image
    :param low_ratio: float, low threshold ratio
    :param high_ratio: float, high threshold ratio
    :return:
    edges: numpy.array(uint8), output edges
    """
    height, width = arr.shape
    maxVal = high_ratio*np.max(arr)
    minVal = low_ratio*maxVal
    edges = np.full((height,width),2,np.uint8)
    edges[arr[: , :] >= maxVal] = 1
    edges[arr[: , :] < minVal] = 0
    found_strong = True
    k = 1
    # Until all edgels are found or 20 loops to avoid infinite loops
    while(found_strong and k<20):
        found_strong = False
        k+=1
        for i in range(0,height):
            for j in range(0,width):
                if edges[i,j] == 2:
                    if np.any(edges[(i-1 if i>0 else 0):(i+2 if i<height-1 else i) , (j-1 if j>0 else 0):(j+2 if j<width-1 else j)] == 1):
                        edges[i , j] = 1
                        found_strong = True
                    else:
                        edges[i , j] = 0
    return (edges*255).astype(np.uint8)
    
    
    
                

def plot_two_images(image1,image2,tittle1=None,tittle2=None,cmap1=None,cmap2=None):
    plt.subplot(1, 2, 1)
    plt.imshow(image1, cmap=cmap1)
    plt.title(tittle1)
    plt.axis("off")
    plt.subplot(1, 2, 2)
    plt.imshow(image2,cmap=cmap2)
    plt.title(tittle2)
    plt.axis("off")
    plt.show()
    
def main():
    building = cv2.imread(filename= "building.jpg", flags= cv2.IMREAD_UNCHANGED)
    building = cv2.cvtColor(building, cv2.COLOR_BGR2RGB)
    
    ksize = create_gaussian_kernel(3,1)
    blurred_image = convolution_2D(building, ksize, cv2.BORDER_REPLICATE)
    blurred_image = blurred_image.astype(np.uint8)
    
    imgBlur = cv2.GaussianBlur(src=building, ksize=(3, 3), sigmaX=1, borderType=cv2.BORDER_REPLICATE)
    
    plot_two_images(image1=blurred_image, image2=imgBlur, tittle1="My Blur", tittle2="CV2 Blur")
    
    gradient_x = sobel_x(cv2.cvtColor(blurred_image, cv2.COLOR_RGB2GRAY))
    gradient_y = sobel_y(cv2.cvtColor(blurred_image, cv2.COLOR_RGB2GRAY))
    
    I_x = cv2.Sobel(cv2.cvtColor(imgBlur, cv2.COLOR_RGB2GRAY).astype(np.float32), -1, dx=1, dy=0, ksize=3, borderType=cv2.BORDER_REPLICATE)
    I_y = cv2.Sobel(cv2.cvtColor(imgBlur, cv2.COLOR_RGB2GRAY).astype(np.float32), -1, dx=0, dy=1, ksize=3, borderType=cv2.BORDER_REPLICATE)
    
    plot_two_images(gradient_x,I_x,"My Sobel dx","CV2 Sobel dx",cmap1="gray",cmap2="gray")
    plot_two_images(gradient_y,I_y,"My Sobel dy","CV2 Sobel dy",cmap1="gray",cmap2="gray")
        
    magnitude, direction = gradient_magnitude_direction(gradient_x, gradient_y)
    
    # Construct Hue Saturation and Value
    hue = ((direction + 360)%360 * (179 / 360)).astype(np.uint8)
    value = (magnitude * 255).astype(np.uint8)
    saturation = np.full_like(hue, 255, dtype=np.uint8)
    
    # Stack Hue Saturation and Value and convert to RGB
    direction_hsv = np.dstack((hue, value, saturation))
    direction_rgb = cv2.cvtColor(direction_hsv, cv2.COLOR_HSV2RGB)
    
    plot_two_images(magnitude,direction_rgb,"My Magnitude","My Direction",cmap1="gray")
    
    arr_max_supr = non_maximum_suppression(magnitude, direction)
    plot_two_images(arr_max_supr, magnitude, "Thinned Edges", "Magnitude", cmap1="gray", cmap2="gray")
    my_edges = hysteresis_thresholding(arr_max_supr,0.05,0.18)
    edges = cv2.Canny(image=blurred_image, threshold1=100, threshold2=200)
    plot_two_images(my_edges,edges,"My Edges","CV2 Edges",cmap1="gray",cmap2="gray")
    
if __name__ == "__main__":
    main()