"""Neural-network layers, losses and utilities (``axyvora.nn``)."""

from .._tensor import Parameter
from . import functional, init, utils
from .modules import layers as _layers
from .modules import loss as _loss
from .modules.layers import *  # noqa: F401,F403
from .modules.loss import *  # noqa: F401,F403
from .modules.module import Module, ModuleDict, ModuleList, ParameterDict, ParameterList, Sequential
from .modules.moe import MoE, moe_aux_loss
from .modules.rnn import GRU, LSTM, RNN, GRUCell, LSTMCell, RNNCell
from .modules.transformer import (
    MLP,
    MultiheadAttention,
    PositionalEncoding,
    Transformer,
    TransformerDecoder,
    TransformerDecoderLayer,
    TransformerEncoder,
    TransformerEncoderLayer,
)

__all__ = [
    "Parameter", "functional", "init", "utils", "Module", "ModuleDict", "ModuleList", "ParameterDict",
    "ParameterList", "Sequential", "RNN", "LSTM", "GRU", "RNNCell", "LSTMCell", "GRUCell", "MLP",
    "MultiheadAttention", "PositionalEncoding", "Transformer", "TransformerDecoder", "TransformerDecoderLayer",
    "TransformerEncoder", "TransformerEncoderLayer", "MoE", "moe_aux_loss",
] + list(_layers.__all__) + list(_loss.__all__)
