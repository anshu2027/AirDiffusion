# Installation guide

This guide installs airdiffusion on Windows, Linux or macOS. The installers put everything in the
airdiffusion folder (a private Python environment called `.venv`), so they do not change your other
Python programs.

- [Before you start](#before-you-start)
- [Windows](#windows)
- [Linux](#linux)
- [macOS (Apple Silicon)](#macos-apple-silicon)
- [Manual installation (any system)](#manual-installation-any-system)
- [Dependencies](#dependencies)
- [Where things are stored](#where-things-are-stored)
- [Check the installation](#check-the-installation)
- [Updating](#updating)
- [Uninstalling](#uninstalling)
- [Installation problems](#installation-problems)

---

## Before you start

You need:

- **A 64-bit system**: Windows 10 or 11, a recent Linux, or macOS 13 or newer on Apple Silicon.
- **Python 3.10 to 3.13.** Python **3.12** is recommended: every library has ready-made builds for
  it. (Python 3.10 works, but newer diffusers versions need 3.11 or later.)
- **A GPU driver** that is up to date:
  - NVIDIA: the latest Game Ready or Studio driver from [nvidia.com](https://www.nvidia.com/Download/index.aspx).
    Driver 570 or newer gets the newest PyTorch builds; older drivers get older builds automatically.
  - AMD (Linux only): ROCm installed as described by AMD.
  - Intel Arc: the latest Arc driver.
  - No supported GPU: airdiffusion still works on the CPU, but very slowly.
- **Disk space**: about 6 GB for the program and its libraries, plus 20 to 110 GB for each model you
  download. An SSD is strongly recommended; models are read from disk while you generate.
- **An internet connection** during installation and while downloading models. Generating images
  does not need one.

---

## Windows

### 1. Install Python

1. Open [python.org/downloads](https://www.python.org/downloads/) and download **Python 3.12**
   (Windows installer, 64-bit).
2. Run the installer. On the first page, tick **"Add python.exe to PATH"**, then click **Install Now**.
3. Optional check: open *Command Prompt* and type `py --version`. It should print `Python 3.12.x`.

### 2. Get airdiffusion

1. On the project's GitHub page, click **Code → Download ZIP** (or download a release).
2. Extract the ZIP to a folder on a drive with plenty of free space, for example `C:\airdiffusion`
   or `E:\airdiffusion`.
   - Prefer a short path without special characters.
   - Avoid folders that are synced to the cloud (OneDrive, Dropbox, Google Drive): model files are huge.

The folder should contain `install.bat`, `run-ui.bat`, `README.md` and the `airdiffusion` folder.

### 3. Run the installer

Double-click **`install.bat`**. It:

1. finds Python 3.12 / 3.11 / 3.13 / 3.10 (in that order of preference),
2. creates a private environment in the `.venv` folder,
3. detects your GPU and installs the matching PyTorch build (NVIDIA CUDA, Intel Arc or CPU), then
   checks that PyTorch can really use the GPU,
4. installs airdiffusion and the model libraries (diffusers, transformers, ...),
5. runs `airdiffusion doctor`, which checks your PC and prints advice.

This downloads about 3 to 5 GB and takes 10 to 30 minutes. When it says **Done**, press a key to close it.

If Windows SmartScreen warns about the `.bat` file, click **More info → Run anyway** (the scripts
are plain text: you can open them in Notepad to read what they do).

### 4. Start the app

Double-click **`run-ui.bat`**. A black console window opens and prints a link like
`http://127.0.0.1:7860/?token=...`, and your browser opens it.

- **Keep the console window open** while you use the app. It shows download progress and errors.
- To quit, close the console window or press **Ctrl+C** in it.
- If the browser does not open, copy the link from the console window into your browser.

Next: [get a model and make your first image](USER_GUIDE.md#your-first-image).

---

## Linux

1. Install Python 3.10 or newer with venv support. Debian / Ubuntu:

   ```bash
   sudo apt install python3 python3-venv python3-pip
   ```

2. Install your GPU driver (NVIDIA driver, or AMD ROCm).
3. Download and extract airdiffusion, open a terminal in its folder and run:

   ```bash
   chmod +x install.sh run-ui.sh
   ./install.sh
   ```

   The installer picks CUDA (NVIDIA), ROCm (AMD, when `/dev/kfd` exists), XPU (Intel Arc) or CPU.
4. Start the app with `./run-ui.sh`.

---

## macOS (Apple Silicon)

1. Install Python 3.12 from [python.org](https://www.python.org/downloads/macos/).
2. Download and extract airdiffusion, open *Terminal* in its folder and run:

   ```bash
   chmod +x install.sh run-ui.sh
   ./install.sh
   ./run-ui.sh
   ```

The GPU is used through Apple's MPS backend. Unified memory is shared between the GPU and the system,
so close other large programs while generating.

---

## Manual installation (any system)

For people who manage Python environments themselves.

```bash
# 1. a virtual environment (Windows: py -3.12 -m venv .venv  then  .venv\Scripts\activate)
python3 -m venv .venv
source .venv/bin/activate

# 2. PyTorch for your hardware - pick the command for your system at https://pytorch.org/get-started/locally/
#    for example NVIDIA with a recent driver:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 3. airdiffusion with the model libraries
pip install ".[models]"            # or: pip install -r requirements.txt  (then run from this folder)

# 4. check and start
python -m airdiffusion doctor
python -m airdiffusion ui
```

PyTorch is deliberately not a declared dependency, so pip never replaces your GPU build with a
CPU-only one. Install it first.

---

## Dependencies

| Package | Version | Why |
|---|---|---|
| Python | 3.10 to 3.13 (3.12 recommended) | runs everything |
| [PyTorch](https://pytorch.org) | a build for your GPU (CUDA, ROCm, XPU, MPS or CPU) | the computation |
| [diffusers](https://github.com/huggingface/diffusers) | ≥ 0.41 | the image pipelines (Qwen-Image 2.1 needs 0.41 or newer) |
| [transformers](https://github.com/huggingface/transformers) | ≥ 5.17 | the text encoders (Qwen-Image 2.1 needs 5.17 or newer) |
| [huggingface_hub](https://github.com/huggingface/huggingface_hub) | ≥ 0.23 | downloading models, the `hf` command |
| accelerate, sentencepiece, protobuf | any recent | used by diffusers / transformers |
| safetensors | any recent (installed with diffusers) | the weight file format |
| numpy, psutil, Pillow | any recent | arrays, memory checks, images |
| imageio, imageio-ffmpeg | optional (`pip install ".[video]"`) | saving videos from video models |
| pytest | optional (`pip install ".[test]"`) | running the tests |

The web UI uses only the Python standard library and loads nothing from the internet.

---

## Where things are stored

| What | Where | Notes |
|---|---|---|
| Program and libraries | the airdiffusion folder, `.venv` inside it | about 6 GB with CUDA PyTorch |
| Models you place yourself | `models` inside the airdiffusion folder | one folder per model, or single `.safetensors` files; see the [user guide](USER_GUIDE.md#getting-models) |
| Models downloaded by airdiffusion | the Hugging Face cache: `C:\Users\<you>\.cache\huggingface\hub` on Windows, `~/.cache/huggingface/hub` elsewhere | move it by setting the environment variable `HF_HOME` to a folder on a bigger drive |
| Generated images | `outputs` inside the airdiffusion folder | the prompt, seed and settings are stored inside each PNG |
| Small cache for single-file checkpoints | `%LOCALAPPDATA%\airdiffusion\cache` on Windows, `~/.cache/airdiffusion` elsewhere | a few MB to a few hundred MB; set `AIRDIFFUSION_CACHE` to move it |

To set an environment variable permanently on Windows: *Start → "Edit the system environment
variables" → Environment Variables → New* (user variable), then start `run-ui.bat` again.

---

## Check the installation

Open a terminal in the airdiffusion folder and run:

```bat
.venv\Scripts\python -m airdiffusion --version
.venv\Scripts\python -m airdiffusion doctor
.venv\Scripts\python -m airdiffusion selftest
```

(On Linux and macOS use `.venv/bin/python` instead of `.venv\Scripts\python`.)

- `doctor` checks the GPU, driver, PyTorch build, RAM, disk space and disk type, and gives advice.
- `selftest` builds tiny random models and checks, on your GPU, that streamed results match normal
  PyTorch results. It takes a few minutes and downloads nothing. If something fails, its report says
  what; please include it when you report a problem.

---

## Updating

1. Download the new version and extract it **over** your existing folder (replace the files).
   Your `.venv`, `models` and `outputs` folders are kept.
2. Run `install.bat` (or `./install.sh`) again. It updates the libraries.
3. Check the version in the top bar of the web UI, or with `python -m airdiffusion --version`.

---

## Uninstalling

1. Delete the airdiffusion folder (this also deletes `.venv`, and `models` / `outputs` if they are
   inside it, so move anything you want to keep first).
2. Optional: delete downloaded models from the Hugging Face cache
   (`C:\Users\<you>\.cache\huggingface\hub\models--...` folders), and the single-file cache
   (`%LOCALAPPDATA%\airdiffusion`).

Nothing else is installed on your system.

---

## Installation problems

| Problem | Fix |
|---|---|
| "Python 3.10 or newer was not found" | Install Python 3.12 from python.org with "Add python.exe to PATH" ticked, then run the installer again. |
| The installer says no usable GPU was found, but you have an NVIDIA GPU | Update the NVIDIA driver, restart the PC, run the installer again. |
| `doctor` says "your PyTorch is a CPU-only build" | Run the installer again after updating the driver. For a manual install, reinstall PyTorch with the CUDA command from pytorch.org. |
| pip errors about building packages / "Microsoft Visual C++ required" | You are probably on a Python version without ready-made builds. Use Python 3.12. |
| Downloads fail behind a company proxy | Set `HTTPS_PROXY` before running the installer, or install on another network. |
| Antivirus blocks or slows the installation | Allow the airdiffusion folder, or pause real-time scanning during installation. |
| "Long path" errors on Windows | Extract airdiffusion to a short path such as `C:\airdiffusion`. |
| Not enough disk space | The program needs about 6 GB; models need 20 to 110 GB each. Free space or use another drive. |

More (problems while generating): [user guide troubleshooting](USER_GUIDE.md#troubleshooting).
