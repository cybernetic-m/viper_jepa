"""Writing annotated frames to GIF and MP4."""

from __future__ import annotations

import os

import cv2
import imageio
import numpy as np


def draw_text(
    image: np.ndarray,
    text: str,
    position: tuple[int, int] = (10, 240),
    max_width: int = 200,
    font: int = cv2.FONT_HERSHEY_SIMPLEX,
    font_scale: float = 0.25,
    color: tuple[int, int, int] = (255, 255, 255),
    border_color: tuple[int, int, int] = (0, 0, 0),
    thickness: int = 1,
) -> None:
    """Draw word-wrapped text onto an image, in place.

    The text is stroked twice — a thicker border pass first, then the fill — so
    it stays readable over both bright and dark parts of the scene.

    Args:
        image: Image to annotate, modified in place.
        text: Text to draw; wrapped on word boundaries.
        position: ``(x, y)`` of the first line's baseline.
        max_width: Maximum line width in pixels.
        font: OpenCV font identifier.
        font_scale: OpenCV font scale.
        color: Fill colour as BGR.
        border_color: Outline colour as BGR.
        thickness: Fill stroke thickness; the outline is two pixels thicker.
    """
    lines: list[str] = []
    current_line = ""
    for word in text.split(" "):
        candidate = f"{current_line}{word} "
        (line_width, _), _ = cv2.getTextSize(candidate, font, font_scale, thickness)
        if line_width < max_width:
            current_line = candidate
        else:
            lines.append(current_line)
            current_line = f"{word} "
    lines.append(current_line)

    x, y = position
    line_height = int(20 * font_scale + 5)
    for line in lines:
        cv2.putText(image, line, (x, y), font, font_scale, border_color, thickness + 2)
        cv2.putText(image, line, (x, y), font, font_scale, color, thickness)
        y += line_height


def save_gif(frames: list[np.ndarray], path: str, caption: str | None = None) -> None:
    """Write frames to an animated GIF, optionally captioned.

    Args:
        frames: Frames as ``uint8`` RGB arrays.
        path: Destination file; parent directories are created.
        caption: Text burned into every frame, e.g. the task instruction.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if caption is not None:
        annotated = []
        for frame in frames:
            image = frame.copy()
            draw_text(image, caption)
            annotated.append(image)
        frames = annotated
    imageio.mimsave(path, frames, duration=50, loop=0)


def save_video(frames: list[np.ndarray], path: str, fps: int = 60) -> None:
    """Write frames to an MP4 file.

    Args:
        frames: Frames as ``uint8`` RGB arrays.
        path: Destination file; parent directories are created.
        fps: Playback frame rate.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    imageio.mimsave(path, frames, fps=fps)
