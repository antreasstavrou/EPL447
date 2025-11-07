import numpy as np
import matplotlib.pyplot as plt
import cv2

def check_resizing(img1, img2, value_thresh=1):
    """
    Check if pixel values agree for img1 and img2 under the given threshold
    :param img1: numpy.array(uint8), input resized img1
    :param img2: numpy.array(uint8), input resized img2
    :param value_thresh: int, pixel value threshold
    :return:
    None
    """
    assert img1.shape == img2.shape
    img1_reshaped = img1.reshape(-1, 3).astype(np.int32)
    img2_reshaped = img2.reshape(-1, 3).astype(np.int32)
    dist = np.abs(img1_reshaped- img2_reshaped)
    n_pixels = np.prod([s for s in img1.shape[:2]])
    dist_per_pixel = np.sum(dist, axis=1)
    n_correct_pixels = np.sum(dist_per_pixel <= img1.shape[-1] * value_thresh)
    pixel_ratio = n_correct_pixels / n_pixels
    print(f'Resizing: {pixel_ratio*100:.1f}% pixels in agreement (thr={value_thresh})')
    

def load_images(image1,image2,image3):
    # Load images and return them
    img1 = cv2.imread(filename=image1, flags= cv2.IMREAD_UNCHANGED)
    img2 = cv2.imread(filename=image2, flags= cv2.IMREAD_UNCHANGED)
    img3 = cv2.imread(filename=image3, flags= cv2.IMREAD_UNCHANGED)
    img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
    img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)
    img3 = cv2.cvtColor(img3, cv2.COLOR_BGR2RGB)
    
    return img1, img2, img3

def plot_two_images(image1,image2,tittle1=None,tittle2=None):
    
    plt.subplot(1, 2, 1)
    plt.imshow(image1)
    plt.title(tittle1)
    plt.axis("off")
    plt.subplot(1, 2, 2)
    plt.imshow(image2)
    plt.title(tittle2)
    plt.axis("off")
    plt.show()
    
def plot_one_image(image,tittle=None):    
    plt.imshow(image)
    plt.title(tittle)
    plt.axis("off")
    plt.show()
    
def double_image_precision(image1,image2):
    # Convert images to double precision
    image1 = image1.astype(np.float64)
    image2 = image2.astype(np.float64)

    # Normalize images since floats must be between 0 and 1 but now they are between 0.0-255.0 because they were integers 
    image1 = (image1 - np.min(image1)) / (np.max(image1) - np.min(image1))
    image2 = (image2 - np.min(image2)) / (np.max(image2) - np.min(image2))
    
    return image1, image2

def add_images_together(image1,image2):
    # Add images together and renormilize
    image = image1 + image2
    # Use min-max normalization to normalize data because it is not between 0 and 1
    image = (image - np.min(image)) / (np.max(image) - np.min(image))
    
    return image

def top_bottom_image(image1,image2):
    # Create a new image so that the top half is the bottom half of image2 and the bottom half is the top half of image1
    image = np.zeros(image1.shape)
    bottom_half = image2[image1.shape[0]//2:,:,:]
    top_half  =image1[:image2.shape[0]//2,:,:]

    image[:image1.shape[0]//2,:,:] = bottom_half
    image[image2.shape[0]//2:,:,:] = top_half
    
    return image

def mix_images_columns(image1,image2):
    # Create a new image such that every column is the corresponding column from image1 and every odd from image2
    image = np.zeros(image1.shape)
    image[:,::2,:] = image2[:,::2,:]
    image[:,1::2,:] = image1[:,1::2,:]
    
    return image

def resize_image(image, scale):
    new_shape = (image.shape[0]*scale[0],image.shape[1]*scale[1],image.shape[2])
    my_resize = np.zeros(shape=(new_shape),dtype=np.float64)

    for i in range(new_shape[0]):
        for j in range(new_shape[1]):
            # Map new pixel to original pixel
            # +- 0.5 to help centering the image
            # and check x,y not to be negative
            x = (i+0.5)/scale[0] -0.5
            x = x if x >= 0 else 0
            y = (j+0.5)/scale[1] -0.5
            y = y if y >= 0 else 0
            
            x1, y1 = int(x), int(y)
            x2, y2 = min(x1+1, image.shape[0]-1), min(y1+1, image.shape[1]-1)

            d1 = x - x1
            d2 = 1 - d1
            d3 = y - y1
            d4 = 1 - d3
            
            v1 = image[x1][y1]
            v2 = image[x2][y1]
            v3 = image[x1][y2]
            v4 = image[x2][y2]
            
            q1 = v1*d2 + v2*d1
            q2 = v3*d2 + v4*d1
            q = q1*d4 + q2*d3
            my_resize[i][j] = q

    # Normalize new image and  ensure valid pixel range
    my_resize = np.clip(my_resize, 0, 255).astype(np.uint8)  
    
    return my_resize

def plot_three_images(image1,image2,image3,tittle1=None,tittle2=None,tittle3=None):
    plt.subplot(1,3,1)
    plt.imshow(image1)
    plt.title(tittle1)
    plt.axis("off")
    plt.subplot(1,3,2)
    plt.imshow(image2)
    plt.title(tittle2)
    plt.axis("off")
    plt.subplot(1,3,3)
    plt.imshow(image3)
    plt.title(tittle3)
    plt.axis("off")
    plt.show()
    

if __name__ == "__main__":
    image1, image2, image3 = load_images('image1.jpg','image2.jpg','image3.png')    
    plot_two_images(image1, image2, "Image 1","Image 2")
    
    image1, image2 = double_image_precision(image1, image2)
    plot_two_images(image1, image2, "Image 1","Image 2")
    
    image_together = add_images_together(image1, image2)
    plot_one_image(image_together)
    
    top_bottom = top_bottom_image(image1, image2)
    plot_one_image(top_bottom)
    
    mix_image = mix_images_columns(image1, image2)
    plot_one_image(mix_image)
    
    my_resize = resize_image(image3,(6,6))
    resised_cv2 = cv2.resize(image3, (image3.shape[1] * 6, image3.shape[0] * 6), interpolation=cv2.INTER_LINEAR)
    plot_three_images(image3,resised_cv2,my_resize,"Image 3","Resized CV2","My Resize")
    check_resizing(resised_cv2,my_resize)
    
    resised_cv2 = cv2.resize(image3, (image3.shape[1] * 38, image3.shape[0] * 22), interpolation=cv2.INTER_LINEAR)
    my_resize = resize_image(image3,(22,38))
    plot_three_images(image3,resised_cv2,my_resize,"Image 3","Resized CV2","My Resize")
    check_resizing(resised_cv2,my_resize)
    