import sys
sys.path.append('droid_slam_kernel')

import os
from tqdm import tqdm
from typing import Optional, List

from droid_slam_kernel.droid_async import DroidAsync

from droid_slam.Config.config import getConfig
from droid_slam.Method.io import getImageSize, image_stream
from droid_slam.Method.render import view_reconstruction

class Detector(object):
    def __init__(
        self,
        model_file_path: Optional[str]=None,
        device: str='cuda:0',
    ) -> None:
        self.config = getConfig()

        self.device = device

        if model_file_path is not None:
            self.loadModel(model_file_path, device)
        return

    def loadModel(
        self,
        model_file_path: str,
        device: str='cuda:0',
    ) -> bool:
        if not os.path.exists(model_file_path):
            print('[ERROR][Detector::loadModel]')
            print('\t model file not exist!')
            print('\t model_file_path:', model_file_path)
            return False

        self.device = device

        self.config.weights = model_file_path
        self.config.frontend_device = device
        self.config.backend_device = device
        return True

    def detectImageFiles(
        self,
        image_file_path_list: List[str],
        fxy: list=[1407, 1407],
    ) -> Optional[dict]:
        valid_image_file_path_list = []

        for image_file_path in image_file_path_list:
            if not os.path.exists(image_file_path):
                print('[WARN][Detector::detectImageFiles]')
                print('\t image file not exist!')
                print('\t image_file_path:', image_file_path)
                continue

            valid_image_file_path_list.append(image_file_path)

        if len(valid_image_file_path_list) == 0:
            print('[ERROR][Detector::detectImageFiles]')
            print('\t all image files not exist!')
            return None

        image_size = getImageSize(valid_image_file_path_list[0])
        assert image_size is not None

        height, width = image_size
        calib = [fxy[0], fxy[1], width / 2.0, height / 2.0]

        droid = None

        for (t, image, intrinsics) in tqdm(image_stream(valid_image_file_path_list, calib)):
            if droid is None:
                self.config.image_size = [image.shape[2], image.shape[3]]
                droid = DroidAsync(self.config)

            droid.track(t, image, intrinsics=intrinsics)

        traj_est = droid.terminate(image_stream(valid_image_file_path_list, calib))

        video = droid.video2

        t = video.counter.value
        save_data = {
            "tstamps": video.tstamp[:t].cpu(),
            "images": video.images[:t].cpu(),
            "disps": video.disps_up[:t].cpu(),
            "poses": video.poses[:t].cpu(),
            "intrinsics": video.intrinsics[:t].cpu()
        }

        return save_data

    def detectImageFolder(
        self,
        image_folder_path: str,
        fxy: list=[1407, 1407],
    ) -> Optional[dict]:
        if not os.path.exists(image_folder_path):
            print('[ERROR][Detector::detectImageFolder]')
            print('\t image folder not exist!')
            print('\t image_folder_path:', image_folder_path)
            return None

        image_filename_list = os.listdir(image_folder_path)
        image_filename_list.sort()

        image_file_path_list = []
        for image_filename in image_filename_list:
            if image_filename.split('.')[-1] not in ['png', 'jpg', 'jpeg']:
                continue

            image_file_path = image_folder_path + image_filename
            image_file_path_list.append(image_file_path)

        return self.detectImageFiles(image_file_path_list, fxy)

    def renderResult(
        self,
        result: dict,
    ) -> List:
        return view_reconstruction(result)
