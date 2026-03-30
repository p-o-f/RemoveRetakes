import sys
import subprocess
import torch

def check_env():
    print("🚀 --- AI Environment Doctor --- 🚀\n")

    # 1. Check Python Version
    print(f"[1] Python version: {sys.version.split()[0]}")

    # 2. Check PyTorch & CUDA (The Big One for your 4080)
    cuda_available = torch.cuda.is_available()
    print(f"[2] PyTorch CUDA Support: {'✅ AVAILABLE' if cuda_available else '❌ NOT FOUND'}")
    if cuda_available:
        print(f"    - GPU Device: {torch.cuda.get_device_name(0)}")
        print(f"    - CUDA Version: {torch.version.cuda}")
    else:
        print("    - WARNING: Your 4080 is NOT being used. Check your torch installation.")

    # 3. Check FFmpeg (Needed for pydub/audio export)
    try:
        ffmpeg_ver = subprocess.check_output(["ffmpeg", "-version"], stderr=subprocess.STDOUT).decode().split('\n')[0]
        print(f"[3] FFmpeg: ✅ FOUND ({ffmpeg_ver[:25]}...)")
    except Exception:
        print("[3] FFmpeg: ❌ NOT FOUND (winget install ffmpeg and RESTART your terminal!)")

    # 4. Check Key Libraries
    libs = ['faster_whisper', 'pydub', 'streamlit']
    print("[4] Library Imports:")
    for lib in libs:
        try:
            __import__(lib)
            print(f"    - {lib}: ✅ Installed")
        except ImportError:
            print(f"    - {lib}: ❌ MISSING (pip install {lib})")

    print("\n--- Diagnostic Finished ---")

if __name__ == "__main__":
    check_env()