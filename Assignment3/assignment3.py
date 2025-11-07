import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.spatial import KDTree    

def load_images(name="corners",color=cv2.COLOR_BGR2RGB):
    relative_path=f"data/{name}"
    images = []
    for filename in os.listdir(relative_path):
        img = cv2.imread(os.path.join(relative_path,filename))
        if img is not None:
            img = cv2.cvtColor(img, color)
            images.append(img)
    return images

def plot_images(images):
    for i in range(len(images)):
        plt.subplot(2, (len(images)+1)//2, i + 1)
        plt.imshow(images[i])
        plt.axis('off')
        plt.title(f"Image {i + 1}")
    
    
def detect_corners(input_image, max_corners=5, quality_level=0.01, min_distance=10, block_size=5, k=0.05):
    """
    Detect corners using Harris Corner Detector
    :param input_image: numpy.array(uint8 or float), input 8-bit or foating-point 32-bit, single-channel
    image
    :param max_corners: int, maximum number of corners to return, if 0 then return all
    :param quality_level: float, parameter characterizing the minimal accepted quality of image corners
    :param min_distance: float, minimum possible Euclidean distance between the returned corners
    :param block_size: int, size of an average block for computing a derivative covariation matrix
    over each pixel neighborhood.
    :param k: float, free parameter of the Harris detector
    :return:
    corners: numpy.array(uint8)), corner coordinates for each input image
    """
    assert max_corners >= 0, "max_corners must be greater than or equal to 0"
    assert quality_level>=0 and quality_level<=1, "quality_level must be between 0 and 1"
    assert min_distance>=0, "min_distance must be greater than or equal to 0"
    assert block_size>=0 and block_size%2!=0, "block_size must be an odd number greater than or equal to 0"
    assert k>=0.04 and k<=0.06, "k must be between 0.04 and 0.06"
    img_gray = cv2.cvtColor(input_image, cv2.COLOR_RGB2GRAY)
    Ix = cv2.Sobel(src=img_gray, ddepth=cv2.CV_64F, dx=1, dy=0, ksize=block_size)
    Iy = cv2.Sobel(src=img_gray, ddepth=cv2.CV_64F, dx=0, dy=1, ksize=block_size)
    # Approximate self difference
    Ixx = Ix**2
    Iyy = Iy**2
    Ixy = Ix*Iy
    # Create window function weights (box kernel of 1s)
    window = np.ones((block_size, block_size))
    # Convolve self difference with box kernel
    Ixx = cv2.filter2D(src=Ixx, ddepth=cv2.CV_64F, kernel=window)
    Iyy = cv2.filter2D(src=Iyy, ddepth=cv2.CV_64F, kernel=window)
    Ixy = cv2.filter2D(src=Ixy, ddepth=cv2.CV_64F, kernel=window)
    # Create Structure Tensor
    S = np.array([[Ixx, Ixy], 
                  [Ixy, Iyy]])
    
    # Calculate R-score
    detS = S[0][0]*S[1][1] - S[0][1]*S[1][0]
    traceS = S[0][0] + S[1][1]
    R_score = detS - k*(traceS**2)
        
    rows, cols = np.where(R_score > quality_level*np.max(R_score))
    points_2D = np.column_stack((rows, cols))
    # Sort in descending order based on the R-score
    points_2D = points_2D[np.argsort(R_score[rows, cols])[::-1]]
    
    points_kdtree = KDTree(points_2D)
    selected_corners = []
    suppresed = np.zeros(len(points_2D),dtype=bool)
    for i in range(len(points_2D)):
        if not suppresed[i]:
            selected_corners.append(points_2D[i])
            neighbours = points_kdtree.query_ball_point(points_2D[i], min_distance)
            suppresed[neighbours] = True
    corners = np.array(selected_corners)
    corners = corners[:max_corners] if max_corners > 0 else corners
    return corners
    

def ransac(src_points, dst_points, ransac_reproj_threshold=2, max_iters=500, inlier_ratio=0.8):
    """
    Estimate the homography transformation using the RANSAC algorithm, while
    identifying inlier correspondences.
    :param src_points: numpy.array(float), coordinates of points in the source image
    :param dst_points: numpy.array(float), coordinates of points in the destination
    image
    :param ransac_reproj_threshold: float, maximum reprojection error allowed to
    classify a point pair as an inlier
    :param max_iters: int, maximum number of RANSAC iterations
    :param inlier_ratio: float, the desired ratio of inliers to total correspondences
    return:
    H: numpy.array(float), the estimated homography matrix using linear
    least-squares
    mask: numpy.array(uint8), mask indicating the inlier correspondences
    """
    assert src_points.shape == dst_points.shape, "src_points and dst_points must have the same shape"
    assert ransac_reproj_threshold >= 0, "ransac_reproj_threshold must be greater than or equal to 0"
    assert max_iters > 0, "max_iters must be greater than 0"
    assert inlier_ratio >= 0 and inlier_ratio <= 1, "inlier_ratio must be between 0 and 1"
    
    best_model = None
    best_fit = -1
    best_mask = None
    i=0
    best_i=0
    while i < max_iters:
        random_indices = np.random.choice(len(src_points), 4, replace=False)
        src = src_points[random_indices].astype(np.float32)
        dst = dst_points[random_indices].astype(np.float32)
        H = cv2.getPerspectiveTransform(src, dst)
        i+= 1
        src_points_homogeneous = np.column_stack((src_points, np.ones(len(src_points))))
        perspective_points = np.dot(H, src_points_homogeneous.T).T
        perspective_points = perspective_points / perspective_points[:,2][:,np.newaxis]
        error = np.sqrt(np.sum((dst_points - perspective_points[:,:2])**2, axis=1))
        mask = np.zeros(len(src_points), dtype=bool)
        mask[error < ransac_reproj_threshold] = True
        mask[random_indices] = True
        fit = np.sum(mask)/len(mask)
        if fit >= best_fit:
            best_fit = fit
            best_model = H
            best_mask = mask
            best_i = i
        if fit > inlier_ratio:
            break
        
    if best_mask is None or best_model is None:
        raise ValueError("RANSAC failed to find a valid model")
    
    src_inliers = src_points[best_mask]
    dst_inliers = dst_points[best_mask]
    
    M = []
    b = []
    for i in range(len(src_inliers)):
        mx, my = src_inliers[i]
        nx, ny = dst_inliers[i]
        M.append([mx, my, 1, 0, 0, 0, -nx*mx, -nx*my])
        M.append([0, 0, 0, mx, my, 1, -ny*mx, -ny*my])
        
    M = np.array(M) 
    
    Minv = np.linalg.pinv(M)
    for nx,ny in dst_inliers:
        b.append(nx)
        b.append(ny)
    b = np.array(b)
    h = np.dot(Minv, b)
    
    h = np.append(h, 1)
    h = h.reshape(3,3)
    
    # print(f"Best model: {best_model}")
    best_model = h
    return best_model, best_mask
            
def circle_corners(input_image, corners):
    output_image = input_image.copy()
    for corner in corners:
        cv2.circle(output_image, center=tuple((corner[1],corner[0])), radius=3, color=[0, 255, 0], thickness=-1, lineType=cv2.LINE_AA)
    return output_image

def circle_cv2_corners(input_image, corners):
    output_image = input_image.copy()
    for corner in corners:
        x, y = corner.astype(np.int32).ravel()
        cv2.circle(output_image, center=(x,y), radius = 3, color=[0, 255, 0], thickness=-1, lineType=cv2.LINE_AA)
    return output_image

def plot_1xn_images(images):
    for i in range(len(images)):
        plt.subplot(1, len(images), i + 1)
        plt.imshow(images[i])
        plt.axis('off')
        plt.title(f"Image {i + 1}")
    

def plot_corners(my_image, cv2_image):
    plt.subplot(1, 2, 1)
    plt.imshow(my_image)
    plt.axis('off')
    plt.title("My Corners")
    plt.subplot(1, 2, 2)
    plt.imshow(cv2_image)
    plt.axis('off')
    plt.title("CV2 Corners")
    
if __name__ == "__main__":
    images = load_images()
    plot_images(images)
    plt.show()
    new_images = []
    cv2_images = []
    for image in images:
        corners = detect_corners(image, max_corners=100, quality_level=0.01, min_distance=10, block_size=5, k=0.05)
        my_image = circle_corners(image, corners)
        new_images.append(my_image)
        
        cv2_corners = cv2.goodFeaturesToTrack(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), maxCorners=100,qualityLevel= 0.01, minDistance=10, blockSize=5, k=0.05,useHarrisDetector=1)
        cv2_image = circle_cv2_corners(image, cv2_corners)
        cv2_images.append(cv2_image)
        
    plt.figure("My Corners")
    plot_images(new_images)
    plt.figure("CV2 Corners")  
    plot_images(cv2_images)
    plt.show(block=False)
    plt.show()
    
    images = load_images(name="panoramas")
    plot_1xn_images(images)
    plt.show()
    images_gray = images.copy()
    for i in range(len(images)):
        images_gray[i] = cv2.cvtColor(images[i], cv2.COLOR_RGB2GRAY)
        
    sift = cv2.SIFT_create()
    kps, descs = [], []
    img_keypoints = []
    for i in range(len(images)):
        k, d = sift.detectAndCompute(images_gray[i], None)
        kps.append(k)
        descs.append(d)
        img_keypoints.append(np.empty(images[i].shape, dtype=np.uint8))
        img_keypoints[i] = cv2.drawKeypoints(images[i], kps[i], img_keypoints[i])
        
    # plot keypoints
    plt.figure("Sift Features")
    plot_1xn_images(img_keypoints)
    plt.show()
    
    bf = cv2.BFMatcher()
    matches = []
    for i in range(len(images)-1):
        matches.append(bf.knnMatch(descs[i], descs[i+1], k=2))
        
    good = []
    for match in matches:
        g= []
        for m,n in match:
            if m.distance < 0.75*n.distance:
                g.append([m])
        good.append(g)
    img_matches = []
    for i in range(len(images)-1):
        img_matches.append(np.empty((max(images[i].shape[0], images[i+1].shape[0]), images[i].shape[1] + images[i+1].shape[1], 3), dtype=np.uint8))
        img_matches[i] = cv2.drawMatchesKnn(images[i], kps[i], images[i+1], kps[i+1], matches1to2=good[i], outImg=img_matches[i],flags=2)
    
    plt.figure("Before Ransac")
    plot_images(img_matches)
    plt.show()
    
    my_inliers = []
    H_list = []
    H_cv2_list = []
    masks_list = []
    new_images = []
    for i in range(len(good)):
        src = np.float32([ kps[i][g[0].queryIdx].pt for g in good[i] ])
        dst = np.float32([ kps[i+1][g[0].trainIdx].pt for g in good[i] ])
        
        H_cv2, masked_cv2 = cv2.findHomography(src, dst, cv2.RANSAC, ransacReprojThreshold=1.0, maxIters=1000)
        H_cv2_list.append(H_cv2)
        H, masked = ransac(src, dst, ransac_reproj_threshold=1.0, max_iters=1000, inlier_ratio=0.8)
        H_list.append(H)
        masks_list.append(masked)
        
        my_inliers.append(np.empty((max(images[i].shape[0], images[i+1].shape[0]), images[i].shape[1] + images[i+1].shape[1], 3), dtype=np.uint8))
        good_points = np.array(good[i])
        inliers = good_points[np.where(np.squeeze(masked))[0]]
        my_inliers[i] = cv2.drawMatchesKnn(images[i], kps[i], images[i+1], kps[i+1], inliers, my_inliers[i], flags=2)
    
    plt.figure("After Ransac")
    plot_images(my_inliers)
    plt.show()
    
    my_left = images[0]
    H = H_list[0]
    for i in range(0,len(images)-1):
        panorama_height = np.maximum(my_left.shape[0],images[i+1].shape[0])
        panorama_width = my_left.shape[1] + images[i+1].shape[1]
        panorama = np.zeros((panorama_height, panorama_width, 3), dtype=np.uint8)
        panorama[0:my_left.shape[0], 0:my_left.shape[1]] = my_left
        if i>0:    
            H = np.dot(H_list[i], H)
        warped_img = cv2.warpPerspective(images[i+1], H, (panorama_width, panorama_height), flags=cv2.WARP_INVERSE_MAP)
        # Blending
        temp_panorama = np.round(0.5 * panorama + 0.5 * warped_img).astype(np.uint8)
        temp_panorama[warped_img == [0, 0, 0]] = panorama[warped_img == [0, 0, 0]]
        temp_panorama[panorama == [0, 0, 0]] = warped_img[panorama == [0, 0, 0]]
        my_left = temp_panorama.copy()
    my_panorama = my_left
    
    my_left = images[0]
    H = H_cv2_list[0]
    for i in range(0,len(images)-1):
        panorama_height = np.maximum(my_left.shape[0],images[i+1].shape[0])
        panorama_width = my_left.shape[1] + images[i+1].shape[1]
        panorama = np.zeros((panorama_height, panorama_width, 3), dtype=np.uint8)
        panorama[0:my_left.shape[0], 0:my_left.shape[1]] = my_left
        if i>0:    
            H = np.dot(H_cv2_list[i], H)
        warped_img = cv2.warpPerspective(images[i+1], H, (panorama_width, panorama_height), flags=cv2.WARP_INVERSE_MAP)
        # Blending
        temp_panorama = np.round(0.5 * panorama + 0.5 * warped_img).astype(np.uint8)
        temp_panorama[warped_img == [0, 0, 0]] = panorama[warped_img == [0, 0, 0]]
        temp_panorama[panorama == [0, 0, 0]] = warped_img[panorama == [0, 0, 0]]
        my_left = temp_panorama.copy()
    panorama_cv2 = my_left
    plt.figure("Panoramas")
    plt.subplot(2,1,1)
    plt.imshow(my_panorama)
    plt.axis('off')
    plt.title("My Panorama")
    plt.subplot(2,1,2)
    plt.imshow(panorama_cv2)
    plt.axis('off')
    plt.title("CV2 Panorama")
    plt.show()
    
    
