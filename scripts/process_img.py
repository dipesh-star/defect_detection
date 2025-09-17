# pylint: disable=no-name-in-module
import numpy as np
# import skimage
from cv2 import imread,resize,Canny,COLOR_BGR2GRAY,cvtColor
# from skimage.feature import 
from skimage import feature as f


def process(img_path): #path: --> Array of the image
    #convert image to array using 
    img = imread(img_path)
    if img is not None:
        img= resize(img,(256,256)) #Resize image
    else:
        print("Failed to load image.")
    #Grayscale image
    img_gray= cvtColor(img, COLOR_BGR2GRAY)
    #Change to numpy array
    img_array=np.array(img_gray)
    return extract_features(img_array)

#Edge detection
def extract_features(img):

    edge =  Canny(img,100,200)
    edge_hist=np.histogram(edge.ravel(),bins=10,range=(0,255))[0] 

    lbp=f.local_binary_pattern(img,P=8,R=1,method="uniform") #The technique works by comparing the intensity of a central pixel to its surrounding neighbors,uniform -> at most 2 changes from 0→1 or 1→0
    lbp_hist=np.histogram(lbp.ravel(),bins=np.arange(11),range=(0,10))[0]

    #combining features
    features= np.concatenate([edge_hist,lbp_hist])
    final_img_features = features.reshape(1, -1) # Reshapes from 1D to 2D (1 sample, n_features)
    
    return final_img_features
    # return features
    


if __name__ == "__main__":
    print('run')
    process(r"D:\defect_detection_project\dataset\phutlalI_bot.jpg")
