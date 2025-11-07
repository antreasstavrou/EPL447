from libs.helper import drawlines, plot_3d_points
import numpy as np
import matplotlib.pyplot as plt
import cv2

def fundamental_matrix_linear_system(pts1, pts2):
    """
    Create linear equations for estimating the fundamental matrix in matrix form
    :param pts1: numpy.array(float), an array Nx2 that holds the source image points
    :param pts2: numpy.array(float), an array Nx2 that holds the destination image points
    :return:
    A: numpy.array(float), an array Nx8 that holds the left side coefficients of the linear equations
    b: numpy.array(float), an array Nx1 that holds the right side coefficients of the linear equations
    """
    assert pts1.shape[0] >= 8, "At least 8 points are required to compute the fundamental matrix."
    assert pts1.shape[1] == 2, "Points should be 2D."
    assert pts2.shape[0] == pts1.shape[0], "The number of points in both images should be the same."
    assert pts2.shape[1] == 2, "Points should be 2D."
    
    N = pts1.shape[0]
    A = np.zeros((N, 8))
    b = -np.ones((N, 1))    
    
    for i in range(N):
        u, v = pts1[i]
        u_prime, v_prime = pts2[i]
        A[i] = [u*u_prime, v*u_prime, u_prime, u*v_prime, v*v_prime, v_prime, u, v]
        
    return A, b

def compute_correspond_epilines(points, which_image, F):
    """
    For points in an image of a stereo pair, computes the corresponding epilines in the other image
    :param points: numpy.array(float), an array Nx2 that holds the image points
    :param which_image: int, index of the image (1 or 2) that contains the points
    :param F: numpy.array(float), fundamental matrix between the stereo pair
    :return:
    epilines: numpy.array(float): an array Nx3 that holds the coefficients of the corresponding
    epipolar lines
    """
    assert points.shape[1] == 2, f"Points should be 2D but is {points.shape}."
    assert which_image in [1, 2], "which_image should be either 1 or 2."
    assert F.shape == (3, 3), "Fundamental matrix should be 3x3."
    
    
    points = np.hstack((points, np.ones((points.shape[0], 1))))
    
    if which_image == 1:
        epilines = np.dot(F, points.T)
    elif which_image == 2:
        epilines = np.dot(F.T, points.T)
        
    epilines = epilines.T
    norms = np.linalg.norm(epilines[:,:2], axis=1, keepdims=True) 
    epilines = epilines / norms
    
    return epilines
    
    
def ransac(src_points, dst_points, ransac_reproj_threshold=2, max_iters=500, inlier_ratio=0.8, normalize=False):
    """
    Calculate the set of inlier correspondences w.r.t. fundamental matrix, using the RANSAC method.
    :param src_points: numpy.array(float), an Nx2 array that holds the coordinates of the points in the
    source image
    :param dst_points: numpy.array(float), an Nx2 array that holds the coordinates of the points in the
    destination image
    :param ransac_reproj_threshold: float, maximum allowed reprojection error to treat a point-epiline pair
    as an inlier
    :param max_iters: int, the maximum number of RANSAC iterations
    :param inlier_ratio: float, ratio of inliers w.r.t. total number of correspondences
    :return:
    F: numpy.array(float), the estimated fundamental matrix using linear least-squares
    mask: numpy.array(uint8), mask that denotes the inlier correspondences
    """
    assert src_points.shape[0] == dst_points.shape[0], "The number of points in both images should be the same."
    assert ransac_reproj_threshold > 0, "ransac_reproj_threshold should be positive."
    assert max_iters > 0, "max_iters should be nonzero positive."
    assert 0 < inlier_ratio < 1, "inlier_ratio should be between 0 and 1."
    
    np.random.seed(123) 

    best_F = None
    best_inliers = None
    best_inlier_count = -1
    N = src_points.shape[0]

    for iteration in range(max_iters):
        try:
            # Randomly sample 8 correspondences
            indices = np.random.choice(N, 8, replace=False)
            src_sample = src_points[indices]
            dst_sample = dst_points[indices]
            
            if normalize:
                src_sample_norm, dst_sample_norm, M1, M2 = points_normalization(src_sample, dst_sample)
                A, b = fundamental_matrix_linear_system(src_sample_norm, dst_sample_norm)
            else:
                A, b = fundamental_matrix_linear_system(src_sample, dst_sample)

            # Solve A x = b
            A_inv = np.linalg.inv(A)
            x = np.dot(A_inv,b)
            x = np.append(x, 1)  # f33 = 1
            F_candidate = x.reshape(3, 3)

            # Denormalize if needed
            if normalize:
                F_candidate = np.dot(np.dot(M2.T, F_candidate), M1)

        except np.linalg.LinAlgError as e:
            if 'Singular matrix' in str(e):
                continue 
            else:
                raise e

        # Compute epilines for src_points 
        epilines = compute_correspond_epilines(src_points, which_image=1, F=F_candidate)
        
        # Compute distance from each dst_point to its corresponding epiline
        a, b, c = epilines[:, 0], epilines[:, 1], epilines[:, 2]
        u_dst, v_dst = dst_points[:, 0], dst_points[:, 1]
        
        numerator = np.abs(a * u_dst + b * v_dst + c)
        denominator = np.sqrt(a**2 + b**2)
        distances = numerator / denominator

        inliers = distances < ransac_reproj_threshold
        inlier_count = np.sum(inliers)

        if inlier_count > best_inlier_count:
            best_inlier_count = inlier_count
            best_F = F_candidate
            best_inliers = inliers

        # Early stopping if good enough
        if (inlier_count / N) > inlier_ratio:
            break

    if best_inliers is None:
        raise ValueError("RANSAC failed to find a valid model.")

    # Re-estimate F using all inliers
    src_inliers = src_points[best_inliers]
    dst_inliers = dst_points[best_inliers]

    if normalize:
        src_inliers_norm, dst_inliers_norm, M1, M2 = points_normalization(src_inliers, dst_inliers)
        A, b = fundamental_matrix_linear_system(src_inliers_norm, dst_inliers_norm)
    else:
        A, b = fundamental_matrix_linear_system(src_inliers, dst_inliers)

    # Least squares solution
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    x = np.append(x, 1)
    F_refined = x.reshape(3, 3)

    if normalize:
        F_refined = np.dot(np.dot(M2.T, F_refined), M1)

    mask = best_inliers.astype(np.uint8).reshape(-1, 1)

    return F_refined, mask

def normalize(points):
        N = points.shape[0]
        centroid = np.mean(points, axis=0)
        shifted = points - centroid 

        mean_dist = np.mean(np.sqrt(np.sum(shifted**2, axis=1)))
        scale = np.sqrt(2) / mean_dist

        M = np.array([
            [scale, 0, -scale * centroid[0]],
            [0, scale, -scale * centroid[1]],
            [0, 0, 1]
        ])

        # Apply normalization
        points_homogeneous = np.hstack([points, np.ones((N,1))])
        points_normalized_homogeneous = np.dot(M, points_homogeneous.T).T
        points_normalized = points_normalized_homogeneous[:, :2] / points_normalized_homogeneous[:, [2]]

        return points_normalized, M

def points_normalization(pts1, pts2):
    """
    Normalize points so that each coordinate system is located at the centroid of the image points and
    the mean square distance of the transformed image points from the origin should be 2 pixels
    :param pts1: numpy.array(float), an Nx2 array that holds the source image points
    :param pts2: numpy.array(float), an Nx2 array that holds the destination image point
    :return:
    pts1_normalized: numpy.array(float), an Nx2 array with the transformed source image points
    pts2_normalized: numpy.array(float), an Nx2 array with the transformed destination image points
    M1: numpy.array(float), an 3x3 array - transformation for source image
    M2: numpy.array(float), an 3x3 array - transformation for destination image
    """
    assert pts1.shape == pts2.shape, "Both arrays must have the same shape."
    assert pts1.ndim == 2 and pts1.shape[1] == 2, "Points must be 2D arrays (Nx2)."

    pts1_normalized, M1 = normalize(pts1)
    pts2_normalized, M2 = normalize(pts2)

    return pts1_normalized, pts2_normalized, M1, M2

def triangulation(P1, pts1, P2, pts2):
    """
    Triangulate pairs of 2D points in the images to a set of 3D points
    :param P1: numpy.array(float), an array 3x4 that holds the projection matrix of camera 1
    :param pts1: numpy.array(float), an array Nx2 that holds the 2D points on image 1
    :param P2: numpy.array(float), an array 3x4 that holds the projection matrix of camera 2
    :param pts2: numpy.array(float), an array Nx2 that holds the 2D points on image 2
    :return:
    pts3d: numpy.array(float), an array Nx3 that holds the reconstructed 3D points
    """
    assert P1.shape == (3,4) and P2.shape == (3,4), "Projections must have the same dimensions of 3x4"
    assert pts1.shape == pts2.shape and pts1.shape[1] == 2, "points must be 2d and the same shape"

    pts3d = []

    for i in range(pts1.shape[0]):
        x1, y1 = pts1[i]
        x2, y2 = pts2[i]

        A = np.array([
            x1*P1[2] - P1[0],
            y1*P1[2] - P1[1],
            x2*P2[2] - P2[0],
            y2*P2[2] - P2[1]
        ])
        _, _, Vt = np.linalg.svd(A)
        X = Vt[-1]
        X = X / X[3] 
        pts3d.append(X[:3])

    return np.array(pts3d)

def run_3d_reconstruction(pts1,pts2,F,K1,K2):
    E = np.dot(K2.T, np.dot(F, K1))

    # Decompose E into R, t
    R1, R2, t = cv2.decomposeEssentialMat(E)

    # Build all 4 possible projection matrices -> Chose the one with both projections infront of the camera
    P1 = np.dot(K1, np.hstack((np.eye(3), np.zeros((3,1)))))
    P2s = [
        # np.dot(K2, np.hstack((R1, t))),
        np.dot(K2, np.hstack((R1, -t))),
        # np.dot(K2, np.hstack((R2, t))),
        # np.dot(K2, np.hstack((R2, -t)))
    ]
    
    for i, P2 in enumerate(P2s):
        pts3d = triangulation(P1, pts1, P2, pts2)

    return pts3d

def plot_epilines(image1_epilines,image2_epilines,image1_corresponding_points,image2_corresponding_points,figname,show=True):
    plt.figure(figname)
    plt.subplot(2,2,1)
    plt.title("Image1 corresponding points")
    plt.imshow(cv2.cvtColor(image1_corresponding_points,cv2.COLOR_BGR2RGB))
    plt.subplot(2,2,2)
    plt.title("Image2 epilines")
    plt.imshow(cv2.cvtColor(image2_epilines,cv2.COLOR_BGR2RGB))
    plt.subplot(2,2,3)
    plt.title("Image1 epilines")
    plt.imshow(cv2.cvtColor(image1_epilines,cv2.COLOR_BGR2RGB))
    plt.subplot(2,2,4)
    plt.title("Image2 corresponding points")
    plt.imshow(cv2.cvtColor(image2_corresponding_points,cv2.COLOR_BGR2RGB))
    if show:
        plt.show()

def main():
    np.random.seed(123)
    # Load images
    img1 = cv2.imread('data/image1.png')
    img2 = cv2.imread('data/image2.png')
    img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    img2_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    plt.subplot(1,2,1)
    plt.imshow(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.subplot(1,2,2)
    plt.imshow(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.show()

    # Extract SIFT keypoints and descriptors
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(img1_gray, None)
    kp2, des2 = sift.detectAndCompute(img2_gray, None)

    # Match descriptors using BFMatcher
    bf = cv2.BFMatcher()
    matches = bf.knnMatch(des1, des2, k=2)

    good_matches = []
    pts1 = []
    pts2 = []
    threshold = 0.75

    for m,n in matches:
        if m.distance < threshold * n.distance:
            good_matches.append(m)
            pts1.append(kp1[m.queryIdx].pt)
            pts2.append(kp2[m.trainIdx].pt)
    good = np.array(good_matches)
    pts1 = np.array(pts1)
    pts2 = np.array(pts2)

    # Plot matches after ratio test
    img_matches = cv2.drawMatchesKnn(img1, kp1, img2, kp2, [good_matches], None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    plt.imshow(cv2.cvtColor(img_matches, cv2.COLOR_BGR2RGB))
    plt.title('SIFT Matches')
    plt.axis('off')
    plt.show()
    
    pts1 = np.vstack(pts1).astype(np.int32)
    pts2 = np.vstack(pts2).astype(np.int32)
    # Compute  fundamental matrix using RANSAC
    F, mask = ransac(pts1, pts2, ransac_reproj_threshold=0.5, max_iters=5000, inlier_ratio=0.9, normalize=False)
    pts1_inliers = pts1[mask.ravel() == 1]
    pts2_inliers = pts2[mask.ravel() == 1]
    
    # Compute fundamental matrix using cv2
    F_cv2, mask_cv2 = cv2.findFundamentalMat(pts1, pts2, method=cv2.FM_RANSAC, ransacReprojThreshold=0.5)
    pts1_inliers_cv2 = pts1[mask_cv2.ravel()==1]
    pts2_inliers_cv2 = pts2[mask_cv2.ravel()==1]
        
    # Plot my inliers matches
    img1_inliers = cv2.drawMatches(img1, kp1, img2, kp2,outImg=None ,matches1to2=good[mask.ravel()==1],flags = 2)
    plt.figure('My Fundamental Matrix Inliers')
    plt.imshow(cv2.cvtColor(img1_inliers, cv2.COLOR_BGR2RGB))
    plt.title('My Fundamental Matrix Inliers')
    plt.axis('off')
    
    # Plot cv2 inliers matches
    img1_inliers_cv2 = cv2.drawMatches(img1,kp1,img2,kp2,outImg=None,matches1to2=good[mask_cv2.ravel()==1],flags=2)
    plt.figure("CV2 Fundamental Matrix Inliers")
    plt.imshow(cv2.cvtColor(img1_inliers_cv2, cv2.COLOR_BGR2RGB))
    plt.title("CV2 Fundamental Matrix Inliers")
    plt.axis('off')
    plt.show()
    
    # Find epilines corresponding to points in image1 and draw this lines on image2
    lines2 = compute_correspond_epilines(pts1_inliers,1,F)
    lines2 = lines2.reshape(-1,3)
    image2_epilines, image1_corresponding_points = drawlines(img2,img1,lines2,pts2_inliers,pts1_inliers)
    # Find epilines corresponding to points in image2 and draw this lines on image1
    lines1 = compute_correspond_epilines(pts2_inliers,2,F)
    lines1 = lines1.reshape(-1,3)
    image1_epilines, image2_corresponding_points = drawlines(img1,img2,lines1,pts1_inliers,pts2_inliers)
    plot_epilines(image1_epilines,image2_epilines,image1_corresponding_points,image2_corresponding_points,"My corresponding epilines",show=False)
    
    img2_cv2, img1_cv2 = np.copy(img1), np.copy(img2)
    lines2_cv2 = cv2.computeCorrespondEpilines(pts1_inliers_cv2.reshape(-1,1,2),1,F_cv2)
    lines2_cv2 = lines2_cv2.reshape(-1,3)
    image2_epilines_cv2, image1_corresponding_epilines_cv2 = drawlines(img2_cv2,img1_cv2,lines2_cv2,pts2_inliers_cv2,pts1_inliers_cv2)
    
    lines1_cv2 = cv2.computeCorrespondEpilines(pts2_inliers_cv2.reshape(-1,1,2),2,F_cv2)
    lines1_cv2 = lines1_cv2.reshape(-1,3)
    image1_epilines_cv2, image2_corresponding_epilines_cv2 = drawlines(img1_cv2,img2_cv2,lines1_cv2,pts1_inliers_cv2,pts2_inliers_cv2)
    plot_epilines(image1_epilines_cv2,image2_epilines_cv2,image1_corresponding_epilines_cv2,image2_corresponding_epilines_cv2,"cv2 corresponding epilines")
    
    # Load camera intrinsics
    data = np.load('data/intrinsics.npz')
    K1 = data['K1']
    K2 = data['K2']
    pts1 = pts1_inliers
    pts2 = pts2_inliers
    
    good_pts3d = run_3d_reconstruction(pts1,pts2,F,K1,K2)
    plt.figure("My Reconstructed 3D Scene from Stereo Pair")
    plot_3d_points(good_pts3d, fig_title="My Reconstructed 3D Scene from Stereo Pair",show=False)
    good_pts3d = run_3d_reconstruction(pts1,pts2,F_cv2,K1,K2)
    plt.figure("cv2 Reconstructed 3D Scene from Stereo Pair")
    plot_3d_points(good_pts3d, fig_title="cv2 Reconstructed 3D Scene from Stereo Pair",show=True)

    # Load good correspondences
    corr = np.load('data/good_correspondences.npz')
    pts1 = corr['pts1']
    pts2 = corr['pts2']

    
    good_pts3d = run_3d_reconstruction(pts1,pts2,F,K1,K2)
    plt.figure("My good correspondences 3D Scene from Stereo Pair")
    plot_3d_points(good_pts3d, fig_title="My good correspondences 3D Scene from Stereo Pair",show=False)
    good_pts3d = run_3d_reconstruction(pts1,pts2,F_cv2,K1,K2)
    plt.figure("cv2 good correspondences 3D Scene from Stereo Pair")
    plot_3d_points(good_pts3d, fig_title="cv2 good correspondences 3D Scene from Stereo Pair",show=True)
    
    
    
if __name__ == "__main__":
    main()