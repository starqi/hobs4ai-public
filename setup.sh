#!/bin/bash

TRAINING_ONLY=${TRAINING_ONLY:-0}

if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    # (Do not leverage lamba.ai existing system packages for faster setup, numpy incompatibilities)
    # python3 -m venv --system-site-packages .venv

    python3 -m venv .venv
fi
source .venv/bin/activate

echo "Installing training dependencies..."
pip install -r requirements-training.txt

if [ "$TRAINING_ONLY" -eq 0 ]; then
    echo "Installing inference dependencies..."
    if [[ "$OSTYPE" == "darwin"* ]]; then
        echo "Detected Darwin"
        CMAKE_ARGS="-DGGML_METAL=on" pip install -r requirements-inference.txt
    elif command -v nvidia-smi &> /dev/null; then
        echo "Detected Nvidia"
        CMAKE_ARGS="-DGGML_CUDA=on" pip install -r requirements-inference.txt
    else
        echo "Using CPU"
        pip install -r requirements-inference.txt
    fi
fi
