import torch.nn as nn
from attention import MultiHeadAttn, SkipConnection
from components import PointwiseFeedForward, Normalize


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttn(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttn(d_model, num_heads, dropout)
        self.ff = PointwiseFeedForward(d_model, d_ff, dropout)
        self.skip = nn.ModuleList([SkipConnection(dropout) for _ in range(3)])

    def forward(self, x, encoder_out, src_mask, tgt_mask):
        x = self.skip[0](x, lambda x: self.self_attn(x, x, x, tgt_mask)[0])
        x = self.skip[1](x, lambda x: self.cross_attn(x, encoder_out, encoder_out, src_mask)[0])
        x = self.skip[2](x, self.ff)
        return x


class DecoderStack(nn.Module):
    def __init__(self, layers: nn.ModuleList) -> None:
        super().__init__()
        self.layers = layers
        self.norm = Normalize()

    def forward(self, x, encoder_out, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, encoder_out, src_mask, tgt_mask)
        return self.norm(x)
