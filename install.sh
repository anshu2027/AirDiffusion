#!/usr/bin/env bash
# airdiffusion installer for Linux and macOS: everything goes into ./.venv and runs on this computer only.
set -u
cd "$(dirname "$0")"
echo
echo "  airdiffusion installer"
echo

PY=""
for c in python3.12 python3.11 python3.13 python3.10 python3 python; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)' 2>/dev/null; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  echo "  Python 3.10 or newer was not found. Install it (Ubuntu/Debian: sudo apt install python3 python3-venv;"
  echo "  macOS: https://www.python.org/downloads/) and run ./install.sh again."
  exit 1
fi

if [ ! -x .venv/bin/python ]; then
  echo "  creating a private Python environment in .venv ..."
  if ! "$PY" -m venv .venv; then
    echo "  could not create the environment (Ubuntu/Debian: sudo apt install python3-venv)"
    exit 1
  fi
fi
VPY="$(pwd)/.venv/bin/python"
"$VPY" -m pip install --upgrade pip wheel --quiet

TORCH_OK=""
while read -r url kind; do
  [ -n "$TORCH_OK" ] && break
  echo
  echo "  installing PyTorch for $kind from $url ..."
  if [ "$url" = "pypi" ]; then
    "$VPY" -m pip install --upgrade torch torchvision || continue
  else
    "$VPY" -m pip install --upgrade torch torchvision --index-url "$url" || continue
  fi
  if "$VPY" install_helper.py check "$kind"; then TORCH_OK="$kind"; fi
done < <("$VPY" install_helper.py torch-candidates)

if [ -z "$TORCH_OK" ]; then
  echo "  PyTorch could not be installed - check the internet connection and run ./install.sh again."
  exit 1
fi
if [ "$TORCH_OK" = "cpu" ]; then
  echo
  echo "  NOTE: no usable GPU was found (or its driver is too old): generation will run on the CPU (slow)."
fi

echo
echo "  installing airdiffusion and the model libraries ..."
"$VPY" -m pip install --upgrade ".[models]" || { echo "  installation failed - see above."; exit 1; }

echo
"$VPY" -m airdiffusion doctor
chmod +x run-ui.sh 2>/dev/null
echo
echo "  Done. Start the app with ./run-ui.sh (it opens in your web browser)."
echo "  Before you use a model, read DISCLAIMER.md and the model's license, and follow them."
