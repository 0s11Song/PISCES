"""Verify both packaged Multi checkpoints load without a build GPU."""
import hashlib
import importlib.metadata
import os
from pathlib import Path
import sys

multi = Path(os.environ.get("MULTI_DIR", "/code/Multi"))
os.chdir(multi)
sys.path.insert(0, str(multi))
from classifier import Multi_AI
from dataset import denoise_UNet
from models.combined_model import CombinedModel
from tinygrad import Device

weights = [multi / "trained_model/weight_0.9954_0.9830.pth",
           multi / "trained_model/denoise_model.pth"]
before = [hashlib.sha256(path.read_bytes()).hexdigest() for path in weights]
Device.DEFAULT = "CPU"
Multi_AI(CombinedModel(), ckpt=str(weights[0]))
denoiser = denoise_UNet()
denoiser.load_weights(str(weights[1]))
after = [hashlib.sha256(path.read_bytes()).hexdigest() for path in weights]
assert before == after, "Checkpoint changed during model loading"
print("Both Multi checkpoints loaded; SHA256 unchanged; tinygrad",
      importlib.metadata.version("tinygrad"), "Python", sys.version.split()[0])
