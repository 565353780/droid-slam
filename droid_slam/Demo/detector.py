import os
import open3d as o3d

from droid_slam.Module.detector import Detector


def demo():
    home = os.environ['HOME']
    model_file_path = home + '/chLi/Model/DROID-SLAM/droid.pth'
    data_folder_path = home + '/chLi/Dataset/GS/haizei_1_v4/'
    image_folder_path = data_folder_path + 'colmap/gs/images/'
    fxy = [1407, 1407]
    device = 'cuda:0'

    detector = Detector(model_file_path, device)

    result = detector.detectImageFolder(image_folder_path, fxy)
    assert result is not None

    print(result.keys())

    geometry_list = detector.renderResult(result)

    pcd = geometry_list[0]
    os.makedirs(data_folder_path + 'droid-slam/', exist_ok=True)
    o3d.io.write_point_cloud(data_folder_path + 'droid-slam/vis_pcd.ply', pcd)
    return True
