"""Fake quantisation matching the browser's W8A8 runtime (src/kfbot_net.h), for QAT and for simulated-int8 evaluation.

The browser quantises every int8 matrix the same way (src/kfbot_net.h quantize and affine): the weights per output row
against their absmax / 127 (src/kfexport.py pack_rows), each input vector at run time against its own absmax / 127,
both rounded half away from zero (C roundf) and clamped to [-127, 127], then y = bias + s_in * s_row * sum(q_in q_w).
`apply(model)` swaps that arithmetic into the trunk matrices the export stores as int8 (seat.0 and every seat block,
pair.0 and every pair block; the actor stays float32, as the KFR2 precision profile allows). The swap only replaces
each module's forward: state_dict keys and values are unchanged, so EMA updates, saving, src/teval.py and
src/kfexport.py work on the same weights.

Gradients use the straight-through estimator (Bengio et al. 2013): the rounding passes the gradient through, the
scales are detached (no learned step size: the runtime has no stored activation scale, so LSQ or PACT would not
match it). The integer product runs in float32 with TF32 off, so it is exact for these small integer codes.
"""
import torch
import torch.nn.functional as F


def round_away(x):
    """C roundf: half away from zero (torch.round is half to even)."""
    return torch.sign(x) * torch.floor(x.abs() + 0.5)


def codes(x, dim):
    """Absmax / 127 scale along `dim` and the straight-through integer codes."""
    scale = x.detach().abs().amax(dim, keepdim=True) / 127.0
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    unit = x / safe
    q = round_away(unit).clamp(-127, 127)
    return unit + (q - unit).detach(), scale


def fake_linear(x, weight, bias):
    with torch.autocast(x.device.type, enabled=False):
        x = x.float()
        qx, sx = codes(x, -1)
        qw, sw = codes(weight.float(), 1)
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            y = F.linear(qx, qw)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32
        y = y * sx * sw.squeeze(1)
        return y + bias.float() if bias is not None else y


def quantized_names(model):
    """The trunk matrices src/kfexport.py actor_tensors stores as per-row int8, except the actor."""
    names = []
    for trunk in ("seat", "pair"):
        layers = getattr(model, trunk)
        names.append(f"{trunk}.0")
        for i in range(2, len(layers)):
            names += [f"{trunk}.{i}.a", f"{trunk}.{i}.b"]
    return names


class FakeQuantLinear(torch.nn.Linear):
    """nn.Linear with the browser's W8A8 forward. Installed by class swap, so deepcopy and state_dict are unchanged."""

    def forward(self, x):
        return fake_linear(x, self.weight, self.bias)


def apply(model, names=None, float_layers=()):
    """Switch the named nn.Linear modules to the W8A8 forward, except `float_layers` (kept float32 in the export's
    precision profile, mode 2). Returns the quantised names."""
    names = quantized_names(model) if names is None else names
    unknown = set(float_layers) - set(quantized_names(model))
    if unknown:
        raise ValueError(f"not int8 trunk matrices: {sorted(unknown)}")
    names = [n for n in names if n not in set(float_layers)]
    for name in names:
        module = model.get_submodule(name)
        if type(module) is not torch.nn.Linear and not isinstance(module, FakeQuantLinear):
            raise TypeError(f"{name} is {type(module).__name__}, not nn.Linear")
        module.__class__ = FakeQuantLinear
    return names


def is_applied(model):
    return any(isinstance(m, FakeQuantLinear) for m in model.modules())
