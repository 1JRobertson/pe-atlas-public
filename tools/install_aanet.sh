#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
runtime="${PE_ATLAS_HOME:-$HOME/Library/Application Support/PE Atlas Public}/AANet"
uv venv --allow-existing --python 3.12 "$runtime/python"
uv pip install --python "$runtime/python/bin/python" 'numpy==2.5.5' 'scipy==1.18.1' 'SimpleITK==2.5.8' 'torch==2.15.0'
"$runtime/python/bin/python" run_aanet.py "$runtime" --install
