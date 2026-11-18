"""HORSE-RM: structure-conditioned license plate recognition with a regime map.

A from-scratch recognizer that feeds a binary structural (Canny) prior into the
reader instead of reconstructing pixels, evaluated across degradation regimes and
plate layouts. No external data or pretrained weights are used.
"""

__version__ = "0.1.0"
