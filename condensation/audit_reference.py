"""Verify released scripts and numerical evidence without running a simulation."""

from pathlib import Path

from physstudio.recording import audit_reference
from . import PRESETS


def main():
    audit_reference(Path(__file__).resolve().parent, PRESETS)


if __name__ == "__main__":
    main()
