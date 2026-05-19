import torch
from PIL import Image
import numpy as np
import io

# Dummy image for testing
img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
img.save('lesion.jpg')
