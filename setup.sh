pip install ninja

conda install anaconda::suitesparse -y

pip install open3d tensorboard scipy opencv-python tqdm \
  matplotlib pyyaml wheel evo gdown

cd ./thirdparty/pytorch_scatter
python setup.py install

cd ../lietorch
python setup.py install

cd ../..
python setup.py install
