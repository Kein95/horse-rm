"""Exponential Moving Average of model weights, used for evaluation."""


class EMA:
    """Shadow copy of all ``state_dict`` entries.

    Float tensors are EMA-updated; non-float buffers (e.g. BatchNorm
    ``num_batches_tracked``, int64) are copied verbatim each step so that
    ``ema.state_dict()`` loads cleanly with ``strict=True`` (no missing keys).
    """

    def __init__(self, decay=0.999):
        self.decay = decay
        self.shadow = None
        self.initialized = False

    def update(self, model):
        sd = model.state_dict()
        if not self.initialized:
            self.shadow = {k: v.clone().detach() for k, v in sd.items()}
            self.initialized = True
        else:
            for k, v in sd.items():
                if v.dtype.is_floating_point:
                    self.shadow[k] = self.decay * self.shadow[k] + (1 - self.decay) * v.detach()
                else:
                    self.shadow[k] = v.clone().detach()

    def apply(self, model):
        if self.shadow is not None:
            model.load_state_dict(self.shadow, strict=False)

    def state_dict(self):
        return self.shadow if self.shadow is not None else {}
