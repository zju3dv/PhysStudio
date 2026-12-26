"""Run a full simulation with an optional shorter render."""

from pathlib import Path

from physstudio import recording
from . import PRESETS, validate_options


def main():
    recording.main(Path(__file__).resolve().parent, PRESETS, validate_options)


if __name__ == "__main__":
    main()
