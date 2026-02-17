import cv2
import cvzone
from cvzone.SelfiSegmentationModule import SelfiSegmentation
import os
from cvzone.FPS import FPS

def resize_image(image, target_width, target_height):
    if image is None:
        return None
    
    h, w = image.shape[:2]
    aspect_ratio = w / h
    target_aspect = target_width / target_height
    
    if aspect_ratio > target_aspect:
        new_width = target_width
        new_height = int(target_width / aspect_ratio)
    else:
        new_height = target_height
        new_width = int(target_height * aspect_ratio)
    
    resized = cv2.resize(image, (new_width, new_height))
    canvas = cv2.resize(resized, (target_width, target_height))
    
    return canvas

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

segmentor = SelfiSegmentation()
fpsReader = FPS()

listImg = os.listdir(os.path.join("imgs"))
print(listImg)
imgPath = [os.path.join("imgs", img) for img in listImg if img.lower().endswith(('.png', '.jpg', '.jpeg'))]
print(imgPath)

indexImg = 0
threshold = 0.8

while True:
    success, img = cap.read()
    if not success:
        break
    
    bg_img = cv2.imread(imgPath[indexImg])
    if bg_img is None:
        indexImg = (indexImg + 1) % len(imgPath)
        continue
    
    bg_img = resize_image(bg_img, img.shape[1], img.shape[0])
    
    if bg_img is None:
        continue
    
    imgOut = segmentor.removeBG(img, bg_img, threshold)
    
    if imgOut is None:
        continue
    
    imgStacked = cvzone.stackImages([img, imgOut], 2, 1)
    fps, imgStacked = fpsReader.update(imgStacked)
    cv2.imshow("Image", imgStacked)
    
    key = cv2.waitKey(1)
    if key == ord('n'):
        indexImg = (indexImg + 1) % len(imgPath)
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()