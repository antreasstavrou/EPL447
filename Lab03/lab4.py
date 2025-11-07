import cv2
import numpy as np
import matplotlib.pyplot as plt
def main():
    # Load image
    img = cv2.imread("building.jpg")
    img_gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    # Corner detection using Harris Corner Detector
    R_score = cv2.cornerHarris(src=img_gray, blockSize=3, ksize=3, k=0.04)
    # Threshold for an optimal value, it may vary depending on the image.
    threshold_harris = 0.01
    corners_harris = np.copy(img)
    rows, cols = np.where(R_score > threshold_harris * R_score.max())
    for i in range(len(rows)):
        # Circling the corners in green
        cv2.circle(img=corners_harris, center=(cols[i], rows[i]), radius=1, color=[0, 255, 0], thickness=-1,
                                                                                        lineType=cv2.LINE_AA)
    # Plot Harris corners
    plt.figure("Corner Detection")
    plt.subplot(1, 2, 1)
    plt.axis("off")
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title("Original Image")
    plt.subplot(1, 2, 2)
    plt.axis("off")
    plt.imshow(cv2.cvtColor(corners_harris, cv2.COLOR_BGR2RGB))
    plt.title("Harris Corners")
    plt.show()
    
if __name__ == "__main__":
    main()