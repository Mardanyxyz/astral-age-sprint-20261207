"""Astral Age Sprint entrypoint (Python 3.13, standard library only).

Copies the entry's still sheet (keyframes.jpg, made from video.mp4 with the
commands in the bounty rules) to /output/entry.png and prints that path.
"""
import os
import shutil


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "entry.png")
    shutil.copyfile(os.path.join(here, "keyframes.jpg"), out)
    print(out)


if __name__ == "__main__":
    main()
