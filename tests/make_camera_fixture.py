"""Build an opt-in Chrome camera replay fixture from licensed local development footage."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from verify_recognition import REPEAT, read_video


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    frames, source_fps = read_video(REPEAT)
    fps = 30
    frame_count = round(len(frames) * fps / source_fps)
    width, height = 640, 480

    def encode(index: int) -> bytes:
        source = frames[min(round(index * source_fps / fps), len(frames) - 1)]
        in_height, in_width = source.shape[:2]
        scale = min(width / in_width, height / in_height)
        scaled_width, scaled_height = round(in_width * scale), round(in_height * scale)
        canvas = np.zeros((height, width, 3), np.uint8)
        x, y = (width - scaled_width) // 2, (height - scaled_height) // 2
        canvas[y:y + scaled_height, x:x + scaled_width] = cv2.resize(source, (scaled_width, scaled_height))
        return b"FRAME\n" + cv2.cvtColor(canvas, cv2.COLOR_BGR2YUV_I420).tobytes()

    encoded = [encode(i) for i in range(frame_count)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        stream.write(f"YUV4MPEG2 W{width} H{height} F{fps}:1 Ip A1:1 C420\n".encode())
        for frame in [encoded[0]] * 90 + encoded + [encoded[-1]] * 120 + encoded + [encoded[-1]] * 120:
            stream.write(frame)


if __name__ == "__main__":
    main()
