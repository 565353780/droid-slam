import os
import cv2
import torch
import numpy as np
from typing import Tuple, Optional, List


def getImageSize(image_file_path: str) -> Optional[Tuple[int, int]]:
    '''
    return:
    height, width
    '''
    if not os.path.exists(image_file_path):
        print('[ERROR][io::getImageSize]')
        print('\t image file not exist!')
        print('\t image_file_path:', image_file_path)
        return None

    image = cv2.imread(image_file_path)

    return image.shape[0], image.shape[1]

def image_stream(image_file_path_list: List[str], calib):
    """ image generator """

    #calib = np.loadtxt(calib, delimiter=" ")
    calib = [1407, 1407, 1920, 1080]
    fx, fy, cx, cy = calib[:4]

    K = np.eye(3)
    K[0,0] = fx
    K[0,2] = cx
    K[1,1] = fy
    K[1,2] = cy

    for t, imfile in enumerate(image_file_path_list):
        image = cv2.imread(imfile)
        if len(calib) > 4:
            image = cv2.undistort(image, K, calib[4:])

        h0, w0, _ = image.shape
        h1 = int(h0 * np.sqrt((384 * 512) / (h0 * w0)))
        w1 = int(w0 * np.sqrt((384 * 512) / (h0 * w0)))

        image = cv2.resize(image, (w1, h1))
        image = image[:h1-h1%8, :w1-w1%8]
        image = torch.as_tensor(image).permute(2, 0, 1)

        intrinsics = torch.as_tensor([fx, fy, cx, cy], dtype=torch.float32)
        intrinsics[0::2] *= (w1 / w0)
        intrinsics[1::2] *= (h1 / h0)

        yield t, image[None], intrinsics
