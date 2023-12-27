import torch
from sequence_model import build_seq2seq
from config import get_config


def test_model_shapes():
    config = get_config()
    model = build_seq2seq(
        src_vocab=5000,
        tgt_vocab=5000,
        seq_len=config["seq_len"],
        d_model=config["d_model"]
    )
    
    batch_size = 2
    seq_len = config["seq_len"]
    
    src = torch.randint(0, 5000, (batch_size, seq_len))
    tgt = torch.randint(0, 5000, (batch_size, seq_len))
    src_mask = torch.ones(batch_size, 1, seq_len, dtype=torch.uint8)
    tgt_mask = torch.triu(torch.ones(1, seq_len, seq_len, dtype=torch.uint8), diagonal=1) == 0
    
    output = model(src, tgt, src_mask, tgt_mask)
    
    assert output.shape == (batch_size, seq_len, 5000), f"Expected {(batch_size, seq_len, 5000)}, got {output.shape}"
    print(f"✓ Model output shape correct: {output.shape}")
    
    encoder_out = model.encode(src, src_mask)
    assert encoder_out.shape == (batch_size, seq_len, config["d_model"]), f"Encoder output shape mismatch"
    print(f"✓ Encoder output shape correct: {encoder_out.shape}")
    
    decoder_out = model.decode(tgt, encoder_out, src_mask, tgt_mask)
    assert decoder_out.shape == (batch_size, seq_len, config["d_model"]), f"Decoder output shape mismatch"
    print(f"✓ Decoder output shape correct: {decoder_out.shape}")
    
    print("✓ All model shapes verified")


if __name__ == "__main__":
    test_model_shapes()
