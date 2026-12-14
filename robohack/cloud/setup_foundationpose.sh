#!/usr/bin/env bash
# Set up FoundationPose for robohack on a GPU machine (Ubuntu 24.04, CUDA 13 toolkit,
# tested on an RTX PRO 6000 Blackwell). Builds into ~/fp-venv, separate from the robohack
# server venv. Clone https://github.com/NVlabs/FoundationPose to ~/FoundationPose and put its
# weights in ~/FoundationPose/weights first (links in its README). Log: run with | tee.
set -euxo pipefail
export PATH=$HOME/.local/bin:/usr/local/cuda-13/bin:$PATH CUDA_HOME=/usr/local/cuda-13
export TORCH_CUDA_ARCH_LIST="12.0" MAX_JOBS=20 FORCE_CUDA=1
sudo -n apt-get update -q >/dev/null && sudo -n apt-get install -y -q libboost-system-dev libeigen3-dev pybind11-dev libgl1 libegl1 libglib2.0-0 ninja-build >/dev/null
cd ~
[ -x fp-venv/bin/python ] || uv venv -q -p 3.12 fp-venv
PY=~/fp-venv/bin/python
uv pip install -q -p $PY torch torchvision --index-url https://download.pytorch.org/whl/cu132
uv pip install -q -p $PY -r ~/FoundationPose/requirements.txt setuptools wheel ninja fastapi uvicorn python-multipart
$PY -c "import torch; print('torch', torch.__version__, torch.cuda.get_device_capability())"
$PY -c "import nvdiffrast.torch" 2>/dev/null || uv pip install -q -p $PY --no-build-isolation "git+https://github.com/NVlabs/nvdiffrast.git"
echo NVDIFFRAST_OK
# PyTorch 2.15 headers need C++20; pytorch3d's setup.py pins C++17
[ -d ~/pytorch3d-src ] || git clone -q --depth 1 https://github.com/facebookresearch/pytorch3d.git ~/pytorch3d-src
sed -i 's/-std=c++17/-std=c++20/' ~/pytorch3d-src/setup.py
uv pip install -q -p $PY --no-build-isolation ~/pytorch3d-src
echo PYTORCH3D_OK
cd ~/FoundationPose/mycpp && rm -rf build && mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DPYTHON_EXECUTABLE=$PY -DPython3_EXECUTABLE=$PY -Dpybind11_DIR=$($PY -c "import pybind11,sys; print(pybind11.get_cmake_dir())" 2>/dev/null || echo /usr/lib/cmake/pybind11) >/dev/null
make -j20 2>&1 | tail -3
echo MYCPP_OK
# mycpp.cluster_poses segfaults with numpy 2; foundationpose_service.py swaps in a numpy copy.
# Run the service:
#   cd <robohack checkout> && FOUNDATIONPOSE_DIR=~/FoundationPose PYTHONPATH=. \
#     ~/fp-venv/bin/python -m uvicorn robohack.cloud.foundationpose_service:app --host 127.0.0.1 --port 8701
