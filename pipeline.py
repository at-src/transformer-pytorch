import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from sequence_model import build_seq2seq
from config import get_config, get_weights_file_path
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from pathlib import Path


def get_text_samples(dataset, lang):
    for row in dataset:
        yield row["translation"][lang]


def create_or_load_tokenizer(config, dataset, lang):
    tok_path = Path(config["tokenizer_file"].format(lang))
    
    if not tok_path.exists():
        tok = Tokenizer(WordLevel(unk_token="[UNK]"))
        tok.pre_tokenizer = Whitespace()
        trainer = WordLevelTrainer(special_tokens=["[UNK]", "[PAD]", "[SOS]", "[EOS]"], 
                                    min_frequency=2)
        tok.train_from_iterator(get_text_samples(dataset, lang), trainer=trainer)
        tok.save(str(tok_path))
    else:
        tok = Tokenizer.from_file(str(tok_path))
    
    return tok


class BilingualCorpus(Dataset):
    def __init__(self, data, src_tok, tgt_tok, src_lang, tgt_lang, seq_len):
        self.data = data
        self.src_tok = src_tok
        self.tgt_tok = tgt_tok
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.seq_len = seq_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        pair = self.data[idx]
        src_text = pair["translation"][self.src_lang]
        tgt_text = pair["translation"][self.tgt_lang]
        
        src_enc = self.src_tok.encode(src_text).ids
        tgt_enc = self.tgt_tok.encode(tgt_text).ids
        
        src_pad = self.seq_len - len(src_enc) - 2
        tgt_pad = self.seq_len - len(tgt_enc) - 1
        
        src_input = torch.tensor([self.src_tok.token_to_id("[SOS]")] + src_enc + 
                                 [self.src_tok.token_to_id("[EOS]")] + 
                                 [self.src_tok.token_to_id("[PAD]")] * src_pad, 
                                 dtype=torch.long)
        
        tgt_input = torch.tensor([self.tgt_tok.token_to_id("[SOS]")] + tgt_enc + 
                                 [self.tgt_tok.token_to_id("[PAD]")] * tgt_pad, 
                                 dtype=torch.long)
        
        tgt_label = torch.tensor(tgt_enc + [self.tgt_tok.token_to_id("[EOS]")] + 
                                [self.tgt_tok.token_to_id("[PAD]")] * tgt_pad, 
                                dtype=torch.long)
        
        return {
            "src": src_input,
            "tgt": tgt_input,
            "label": tgt_label,
            "src_mask": (src_input != self.src_tok.token_to_id("[PAD]")).unsqueeze(0).unsqueeze(1),
            "tgt_mask": BilingualCorpus.causal_mask(tgt_input.shape[0])
        }

    @staticmethod
    def causal_mask(size):
        mask = torch.triu(torch.ones(1, size, size, dtype=torch.uint8), diagonal=1) == 0
        return mask


def load_corpus(config):
    ds = load_dataset(config["datasource"], 
                      f"{config['lang_src']}-{config['lang_tgt']}",
                      split="train")
    return ds


def run_training():
    config = get_config()
    Path(config["model_folder"]).mkdir(parents=True, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    dataset = load_corpus(config)
    src_tok = create_or_load_tokenizer(config, dataset, config["lang_src"])
    tgt_tok = create_or_load_tokenizer(config, dataset, config["lang_tgt"])
    
    src_vocab = src_tok.get_vocab_size()
    tgt_vocab = tgt_tok.get_vocab_size()
    
    model = build_seq2seq(src_vocab, tgt_vocab, config["seq_len"], 
                         config["d_model"]).to(device)
    
    corpus = BilingualCorpus(dataset, src_tok, tgt_tok, 
                            config["lang_src"], config["lang_tgt"],
                            config["seq_len"])
    
    train_size = int(0.9 * len(corpus))
    val_size = len(corpus) - train_size
    train_set, val_set = random_split(corpus, [train_size, val_size])
    
    train_loader = DataLoader(train_set, batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(val_set, batch_size=config["batch_size"])
    
    opt = torch.optim.Adam(model.parameters(), lr=config["lr"], eps=1e-9)
    crit = nn.CrossEntropyLoss(ignore_index=tgt_tok.token_to_id("[PAD]"), 
                               label_smoothing=0.1)
    
    writer = SummaryWriter(config["experiment_name"])
    
    for epoch in range(config["num_epochs"]):
        model.train()
        epoch_loss = 0
        
        pbar = tqdm(train_loader, desc=f"epoch {epoch}")
        for batch_idx, batch in enumerate(pbar):
            src = batch["src"].to(device)
            tgt = batch["tgt"].to(device)
            label = batch["label"].to(device)
            src_mask = batch["src_mask"].to(device)
            tgt_mask = batch["tgt_mask"].to(device)
            
            out = model(src, tgt, src_mask, tgt_mask)
            loss = crit(out.view(-1, tgt_vocab), label.view(-1))
            
            epoch_loss += loss.item()
            pbar.set_postfix({"loss": loss.item()})
            
            opt.zero_grad()
            loss.backward()
            opt.step()
            
            writer.add_scalar("train_loss", loss.item(), 
                            epoch * len(train_loader) + batch_idx)
        
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                src = batch["src"].to(device)
                tgt = batch["tgt"].to(device)
                label = batch["label"].to(device)
                src_mask = batch["src_mask"].to(device)
                tgt_mask = batch["tgt_mask"].to(device)
                
                out = model(src, tgt, src_mask, tgt_mask)
                loss = crit(out.view(-1, tgt_vocab), label.view(-1))
                val_loss += loss.item()
        
        avg_val = val_loss / len(val_loader)
        writer.add_scalar("val_loss", avg_val, epoch)
        print(f"avg epoch loss: {epoch_loss / len(train_loader):.4f}, val loss: {avg_val:.4f}")
        
        weights_path = get_weights_file_path(config, str(epoch))
        torch.save(model.state_dict(), weights_path)


def generate_translation(model, src_tokens, src_tok, tgt_tok, max_len, device):
    model.eval()
    src_mask = (src_tokens != src_tok.token_to_id("[PAD]")).unsqueeze(0).unsqueeze(1).to(device)
    encoder_out = model.encode(src_tokens.to(device), src_mask)
    
    ys = torch.ones(1, 1, dtype=torch.long).fill_(tgt_tok.token_to_id("[SOS]")).to(device)
    
    for _ in range(max_len - 1):
        tgt_mask = BilingualCorpus.causal_mask(ys.shape[1]).to(device)
        
        with torch.no_grad():
            out = model.decode(ys, encoder_out, src_mask, tgt_mask)
            probs = torch.softmax(model.proj(out[:, -1]), dim=-1)
            next_token = torch.argmax(probs, dim=-1)
        
        if next_token.item() == tgt_tok.token_to_id("[EOS]"):
            break
        
        ys = torch.cat([ys, next_token.unsqueeze(0).unsqueeze(0)], dim=1)
    
    return ys[0]


def validate_model(model, val_loader, device, tgt_vocab_size, tgt_tok, crit):
    model.eval()
    val_loss = 0
    num_samples = 0
    
    with torch.no_grad():
        for batch in val_loader:
            src = batch["src"].to(device)
            tgt = batch["tgt"].to(device)
            label = batch["label"].to(device)
            src_mask = batch["src_mask"].to(device)
            tgt_mask = batch["tgt_mask"].to(device)
            
            out = model(src, tgt, src_mask, tgt_mask)
            loss = crit(out.view(-1, tgt_vocab_size), label.view(-1))
            
            val_loss += loss.item() * src.shape[0]
            num_samples += src.shape[0]
    
    return val_loss / num_samples


if __name__ == "__main__":
    run_training()
