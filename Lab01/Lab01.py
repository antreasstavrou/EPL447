import numpy as np
import cv2
import matplotlib.pyplot as plt

lenaImg = cv2.imread(filename='Lenna.png', flags=cv2.IMREAD_COLOR)
lenaGray = cv2.cvtColor(lenaImg, cv2.COLOR_BGR2GRAY)
plt.subplot(1,2,1)
plt.imshow(cv2.cvtColor(lenaImg, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.title('Lena')


plt.subplot(1,2,2)
plt.imshow(cv2.cvtColor(lenaGray, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.title('LenaGray')
plt.show()