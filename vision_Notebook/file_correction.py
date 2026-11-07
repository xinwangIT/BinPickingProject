from pathlib import Path
import os
def correct_fold(pth):
    if pth.exists():
        for file in pth.iterdir():
            os.remove(file)
    else:
        print("path not found")

pth = Path("/Users/ITSum/Desktop/RealSenseD405/l515_callibration_25")
correct_fold(pth)