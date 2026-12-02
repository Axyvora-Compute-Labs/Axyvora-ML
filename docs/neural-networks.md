# Neural networks (`axyvora.nn`)

## Modules

Subclass `nn.Module`, assign parameters / sub-modules / buffers in `__init__`, implement `forward`:

```python
import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F

class Classifier(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(n_in, 128), nn.GELU(), nn.Dropout(0.1))
        self.head = nn.Linear(128, n_out)
        self.register_buffer("calls", ax.zeros(1))   # saved in state_dict, not trained

    def forward(self, x):
        return self.head(self.body(x))
```

Module API (PyTorch compatible): `parameters()`, `named_parameters()`, `buffers()`, `children()`,
`modules()`, `train()` / `eval()`, `zero_grad()`, `requires_grad_()` (plus `freeze()` / `unfreeze()`),
`state_dict()` / `load_state_dict(strict=True)`, `to(dtype | device)`, `apply(fn)`,
`register_forward_hook` / `register_forward_pre_hook`, `num_parameters()`.
Containers: `Sequential`, `ModuleList`, `ModuleDict`, `ParameterList`, `ParameterDict`.

## Layer catalogue

| Category | Layers |
|---|---|
| Linear | `Linear`, `Bilinear`, `Identity`, `Flatten`, `Unflatten`, `MLP` |
| Convolution | `Conv1d`, `Conv2d`, `ConvTranspose1d`, `ConvTranspose2d` (stride, padding incl. `"same"`, dilation, groups, padding modes `zeros` / `reflect` / `replicate` / `circular`) |
| Pooling / resampling | `MaxPool1d/2d`, `AvgPool1d/2d`, `AdaptiveAvgPool1d/2d`, `GlobalAvgPool2d`, `Upsample` (nearest, bilinear), `PixelShuffle` |
| Normalisation | `BatchNorm1d/2d`, `LayerNorm`, `GroupNorm`, `InstanceNorm2d`, `RMSNorm` |
| Regularisation | `Dropout`, `Dropout2d` |
| Embedding | `Embedding` (with `padding_idx`, `from_pretrained`) |
| Recurrent | `RNN`, `LSTM`, `GRU` (multi-layer, bidirectional, `batch_first`, inter-layer dropout) and `RNNCell`, `LSTMCell`, `GRUCell` |
| Attention | `MultiheadAttention`, `TransformerEncoderLayer`, `TransformerEncoder`, `TransformerDecoderLayer`, `TransformerDecoder`, `Transformer`, `PositionalEncoding` |
| Activations | `ReLU`, `ReLU6`, `LeakyReLU`, `PReLU`, `ELU`, `SELU`, `CELU`, `GELU` (exact / tanh), `SiLU`/`Swish`, `Mish`, `Softplus`, `Softsign`, `Sigmoid`, `Tanh`, `Hardtanh`, `Hardsigmoid`, `Hardswish`, `LogSigmoid`, `Softmax`, `LogSoftmax`, `Softmin`, `GLU`, `Threshold` |

Everything is also available functionally in `axyvora.nn.functional` (`F.conv2d`, `F.layer_norm`,
`F.scaled_dot_product_attention`, `F.interpolate`, `F.pad` …).

## Losses

`MSELoss`, `L1Loss`, `SmoothL1Loss`, `HuberLoss`, `CrossEntropyLoss` (class indices or probabilities,
`weight`, `ignore_index`, `label_smoothing`), `NLLLoss`, `BCELoss`, `BCEWithLogitsLoss` (`pos_weight`),
`KLDivLoss`, `CosineEmbeddingLoss`, `MarginRankingLoss`, `TripletMarginLoss`, `HingeEmbeddingLoss`,
`GaussianNLLLoss`, `PoissonNLLLoss`, `FocalLoss`. As in PyTorch, inputs with more than two dimensions use
axis 1 as the class axis.

## Initialisation

`nn.init` provides `uniform_`, `normal_`, `constant_`, `zeros_`, `ones_`, `eye_`, `xavier_uniform_`,
`xavier_normal_`, `kaiming_uniform_`, `kaiming_normal_`, `orthogonal_`, `trunc_normal_` and `calculate_gain`.
Default layer initialisations match PyTorch.

## Loading PyTorch weights

Parameter names, shapes and conventions match PyTorch (`weight` is `(out, in)`; conv weights are
`(out, in/groups, kh, kw)`; LSTM gates `i, f, g, o`; GRU gates `r, z, n`; `in_proj_weight` for attention).
A PyTorch checkpoint can therefore be loaded directly:

```python
# in a PyTorch environment
from safetensors.torch import save_file
save_file(torch_model.state_dict(), "weights.safetensors")

# in Axyvora
model.load_state_dict(ax.load_safetensors("weights.safetensors"))
```

The test-suite verifies this against PyTorch for every major layer (outputs, input gradients and parameter
gradients agree to ~1e-7 in float64).

## Mask conventions

* `nn.MultiheadAttention` follows PyTorch: boolean `attn_mask` / `key_padding_mask` entries that are `True`
  are **excluded** from attention; float masks are added to the scores.
* `F.scaled_dot_product_attention` follows PyTorch's functional API: boolean `True` means **may attend**.
* `is_causal=True` builds a causal mask (also for different query/key lengths).
* Fully-masked rows produce a uniform distribution instead of NaN.

## Utilities

* `nn.utils.clip_grad_norm_`, `clip_grad_value_`, `parameters_to_vector`, `vector_to_parameters`.
* `ax.utils.summary(model, input_size=(1, 3, 32, 32))` prints a layer table with output shapes and
  parameter counts.
