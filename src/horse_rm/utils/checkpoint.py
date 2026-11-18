"""Checkpoint save / load helpers."""
import torch


def save_checkpoint(path, state_dict, **meta):
    """Save a model (or EMA) state dict plus arbitrary metadata."""
    torch.save({'model': state_dict, **meta}, path)


def load_checkpoint(path, map_location='cpu'):
    return torch.load(path, map_location=map_location)
