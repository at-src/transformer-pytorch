import torch
import torch.nn as nn
from components import TokenEmbed, SeqEncoding
from encoder import EncoderStack, EncoderLayer
from decoder import DecoderStack, DecoderLayer


class OutputProjection(nn.Module):
    def __init__(self, d_model: int, vocab_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        return torch.log_softmax(self.proj(x), dim=-1)


class Seq2SeqModel(nn.Module):
    def __init__(self, enc: EncoderStack, dec: DecoderStack, src_embed: TokenEmbed, 
                 tgt_embed: TokenEmbed, src_pos: SeqEncoding, tgt_pos: SeqEncoding, 
                 proj: OutputProjection) -> None:
        super().__init__()
        self.encoder = enc
        self.decoder = dec
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.src_pos = src_pos
        self.tgt_pos = tgt_pos
        self.proj = proj

    def encode(self, src, src_mask):
        src = self.src_embed(src)
        src = self.src_pos(src)
        return self.encoder(src, src_mask)

    def decode(self, tgt, encoder_out, src_mask, tgt_mask):
        tgt = self.tgt_embed(tgt)
        tgt = self.tgt_pos(tgt)
        return self.decoder(tgt, encoder_out, src_mask, tgt_mask)

    def forward(self, src, tgt, src_mask, tgt_mask):
        encoder_out = self.encode(src, src_mask)
        decoder_out = self.decode(tgt, encoder_out, src_mask, tgt_mask)
        output = self.proj(decoder_out)
        return output


def build_seq2seq(src_vocab: int, tgt_vocab: int, seq_len: int, d_model: int = 512,
                  num_heads: int = 8, num_layers: int = 6, d_ff: int = 2048, 
                  dropout: float = 0.1) -> Seq2SeqModel:
    
    src_embed = TokenEmbed(d_model, src_vocab)
    tgt_embed = TokenEmbed(d_model, tgt_vocab)
    
    src_pos = SeqEncoding(d_model, seq_len, dropout)
    tgt_pos = SeqEncoding(d_model, seq_len, dropout)
    
    encoder_layers = nn.ModuleList([
        EncoderLayer(d_model, num_heads, d_ff, dropout) 
        for _ in range(num_layers)
    ])
    encoder = EncoderStack(encoder_layers)
    
    decoder_layers = nn.ModuleList([
        DecoderLayer(d_model, num_heads, d_ff, dropout) 
        for _ in range(num_layers)
    ])
    decoder = DecoderStack(decoder_layers)
    
    proj = OutputProjection(d_model, tgt_vocab)
    
    model = Seq2SeqModel(encoder, decoder, src_embed, tgt_embed, 
                         src_pos, tgt_pos, proj)
    
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    
    return model
