import torch
import torch.nn as nn
import torch
import torch.nn as nn
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
input_dim = tokenizer.vocab_size
pad_idx = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

class LSTMNModel(nn.Module):
    def __init__(self, input_dim, emb_dim=128, hidden_dim=128, pad_idx=0):
        super().__init__()
        self.input_dim = input_dim
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(input_dim, emb_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, batch_first=True)
        #self.dropout = nn.Dropout(0.1)
        self.fc = nn.Linear(hidden_dim, input_dim)

    def forward(self, input_ids):
        x = self.embedding(input_ids)
        rnn_out, _ = self.lstm(x)
        #rnn_out = self.dropout(rnn_out)
        logits = self.fc(rnn_out)
        return logits

    @torch.no_grad()
    def generate_next_tokens(self, input_ids, max_new_tokens=50):
        self.eval()
        generated = input_ids.clone()
        for _ in range(max_new_tokens):
            logits = self.forward(generated)
            next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)
            if next_token[0].item() == self.pad_idx:
                break
        return generated
    

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = LSTMNModel(input_dim=input_dim, pad_idx=pad_idx).to(device)