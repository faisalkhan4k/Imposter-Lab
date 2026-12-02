"""Load the original character sprites on demand; no rendering at import."""
from functools import lru_cache
from PIL import Image
import numpy as np
from .config import ASSET_DIR

@lru_cache(maxsize=1)
def load_sprites():
    crew_img = np.array(Image.open(ASSET_DIR / "Green.webp").convert("RGBA"))
    impostor_img = np.array(Image.open(ASSET_DIR / "Red_old_design.webp").convert("RGBA"))
    return crew_img, impostor_img
