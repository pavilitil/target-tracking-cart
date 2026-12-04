#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

export OMP_NUM_THREADS=2
export OMP_WAIT_POLICY=PASSIVE
export GOMP_SPINCOUNT=0
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

if [ ! -d "venv" ] || [ ! -x "venv/bin/python" ]; then
    echo "[RobotCart] Створення віртуального середовища venv (--system-site-packages)..."
    python3 -m venv --system-site-packages venv
    ./venv/bin/pip install --upgrade pip
    # CPU-only PyTorch avoids downloading ~3 GB of unnecessary NVIDIA CUDA libraries on RPi4 / laptops
    ./venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    ./venv/bin/pip install -r requirements.txt ncnn
fi

if [ -e /dev/ttyUSB0 ] && ! groups "$USER" | grep -qE '\bdialout\b'; then
    echo "[RobotCart] Увага: користувач $USER не в групі dialout. Для доступу до /dev/ttyUSB0 виконайте: sudo usermod -aG dialout $USER"
fi

exec ./venv/bin/python app.py
