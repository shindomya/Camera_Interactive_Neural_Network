import numpy as np
import cv2
from numpy import random 

path = "./numb_data_set"


for i in range(19):
    for j in range(100):
        img = cv2.imread(f"{path}/{i:02d}.jpg")
        

        height, width = img.shape[:2]
        tx, ty = random.randint(100), random.randint(50)

        translation_matrix = np.float32([
            [1,0,tx],
            [0,1,ty]
        ])
        
        translated_img = cv2.warpAffine(img, translation_matrix, (width, height))
        
        height_n, width_n = translated_img.shape[:2]
        center = (width_n // 2, height_n // 2)
        angle = random.randint(64) + random.rand()
        scale = (random.randint(15) + 90) / 100
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, scale)
        rotated_image = cv2.warpAffine(translated_img, rotation_matrix, (width_n, height_n))

        cv2.imwrite(f"{path}/{i + 20},{j}.jpg",rotated_image)
        
