import torch.nn as nn
from attention import MultiHeadAttn, SkipConnection
from components import PointwiseFeedForward, Normalize


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttn(d_model, num_heads, dropout)
        self.ff = PointwiseFeedForward(d_model, d_ff, dropout)
        self.skip = nn.ModuleList([SkipConnection(dropout) for _ in range(2)])

    def forward(self, x, mask):
        x = self.skip[0](x, lambda x: self.self_attn(x, x, x, mask)[0])
        x = self.skip[1](x, self.ff)
        return x


class EncoderStack(nn.Module):
    def __init__(self, layers: nn.ModuleList) -> None:
        super().__init__()
        self.layers = layers
        self.norm = Normalize()

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)
