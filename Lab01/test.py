import os
import numpy as np
import cv2
from matplotlib import pyplot as plt
import urllib.request


def main():
    img1_name = "building_left.jpg"
    img2_name = "building_right.jpg"

    # Download images
    if not os.path.isfile(img1_name) or not os.path.isfile(img2_name):
        base_url = "https://github.com/marios2019/CS447-Computer-Vision-Spring-2024-2025/blob/main/assets/images/"
        img1_url = os.path.join(base_url, img1_name + '?raw=true')
        img2_url = os.path.join(base_url, img2_name + '?raw=true')
        urllib.request.urlretrieve(img1_url, img1_name)
        urllib.request.urlretrieve(img2_url, img2_name)

    # Load images
    img1 = cv2.imread(img1_name, cv2.IMREAD_UNCHANGED)
    img2 = cv2.imread(img2_name, cv2.IMREAD_UNCHANGED)

    # Convert to gray scale
    img1GRAY = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    img2GRAY = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # Initiate SIFT detector
    sift = cv2.SIFT.create()

    # find the keypoints and descriptors with SIFT
    kp1, des1 = sift.detectAndCompute(img1GRAY, None)
    kp2, des2 = sift.detectAndCompute(img2GRAY, None)

    # BFMatcher with default params
    bf = cv2.BFMatcher()
    matches = bf.knnMatch(des1, des2, k=2)

    # Apply ratio test
    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append([m])

    # cv2.drawMatchesKnn expects list of lists as matches.
    img3 = np.empty((max(img1.shape[0], img2.shape[0]), img1.shape[1] + img2.shape[1], 3), dtype=np.uint8)
    cv2.drawMatchesKnn(img1, kp1, img2, kp2, outImg=img3, matches1to2=good, flags=2)

    # Plot images
    plt.figure("Feature Matching")

    ax1 = plt.subplot(2, 2, 1)
    ax1.axis("off")  # Remove axes
    ax1.imshow(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB))  # Convert BGR to RGB
    ax1.set_title("Left Image")

    ax2 = plt.subplot(2, 2, 2)
    ax2.axis("off")
    ax2.imshow(cv2.cvtColor(img2, cv2.COLOR_BGR2RGB))
    ax2.set_title("Right Image")

    ax3 = plt.subplot2grid((2, 2), (1, 0), colspan=2)
    ax3.axis("off")
    ax3.imshow(cv2.cvtColor(img3, cv2.COLOR_BGR2RGB))
    ax3.set_title('Feature Correspondences')

    plt.show()


if __name__ == '__main__':
    main()