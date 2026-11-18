"""Tiny numpy renderer (no pygame / display needed, works on Kaggle)."""

from __future__ import annotations

import numpy as np

BG = np.array([245, 245, 240], np.float32)
WALL = np.array([70, 70, 70], np.float32)
RED_ZONE = np.array([250, 190, 190], np.float32)
GREEN_ZONE = np.array([185, 235, 185], np.float32)
RED_AGENT = np.array([200, 30, 30], np.float32)
BLUE_AGENT = np.array([30, 70, 210], np.float32)


def render_state(state: np.ndarray, cell: int = 8) -> np.ndarray:
    """Render a ``(H, W, 7)`` global state (``env.state()``) to an RGB uint8 image."""
    H, W, _ = state.shape
    img = np.tile(BG, (H, W, 1))
    img[state[..., 5] > 0] = RED_ZONE
    img[state[..., 6] > 0] = GREEN_ZONE
    img[state[..., 0] > 0] = WALL
    for pres, hp, col in ((1, 2, RED_AGENT), (3, 4, BLUE_AGENT)):
        m = state[..., pres] > 0
        a = 0.35 + 0.65 * np.clip(state[..., hp], 0, 1)[..., None]  # faded = low HP
        img = np.where(m[..., None], a * col + (1 - a) * img, img)
    img = np.repeat(np.repeat(img, cell, 0), cell, 1)
    if cell >= 4:  # faint grid
        img[::cell, :, :] *= 0.93
        img[:, ::cell, :] *= 0.93
    return img.clip(0, 255).astype(np.uint8)


def save_gif(frames, path: str, fps: int = 8) -> str:
    """Save a list of RGB frames as an animated GIF (needs Pillow)."""
    from PIL import Image

    ims = [Image.fromarray(f) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(1000 / fps), loop=0)
    return path
