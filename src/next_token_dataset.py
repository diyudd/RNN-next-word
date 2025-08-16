import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from collections import Counter

df_t = pd.read_csv("data/train.csv", header=None)  
texts_t = df_t[0].tolist()
df_test = pd.read_csv("data/test.csv", header=None)  
texts_test = df_test[0].tolist()
df_v = pd.read_csv("data/val.csv", header=None)  
texts_v = df_v[0].tolist()

# Токенизатор
tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
# Токенизация
def tokenize_texts(text_list):
    return tokenizer(text_list, truncation=True, padding=False)["input_ids"]

pad_token = tokenizer.pad_token_id or tokenizer.eos_token_id

train_tokens = tokenize_texts(texts_t)
val_tokens = tokenize_texts(texts_v)
test_tokens = tokenize_texts(texts_test)

class SentimentDataset(Dataset):
    def __init__(self, tokenized_texts, max_len=50):
        self.data = []
        for tokens in tokenized_texts:
            if len(tokens) < 2:
                continue
            tokens = tokens[:max_len]
            X = tokens[:-1]  # всё кроме последнего
            Y = tokens[1:]   # всё кроме первого
            self.data.append((torch.tensor(X, dtype=torch.long),
                              torch.tensor(Y, dtype=torch.long)))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]
    
def collate_fn(batch):
    xs, ys = zip(*batch)
    xs_padded = pad_sequence(list(xs), batch_first=True, padding_value=pad_token)
    ys_padded = pad_sequence(list(ys), batch_first=True, padding_value=-100)  # -100 для игнора в CrossEntropy
    return xs_padded, ys_padded    
    


train_dataset = SentimentDataset(train_tokens)
val_dataset = SentimentDataset(val_tokens)
test_dataset = SentimentDataset(test_tokens)

batch_size = 64

train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

print(f'Количество батчей в train_dataloader: {len(train_dataloader)}')
print(f'Количество батчей в val_dataloader: {len(val_dataloader)}')
print(f'Количество батчей в test_dataloader: {len(test_dataloader)}')

print('Размерности батчей:')
batch = next(iter(train_dataloader))
xb, yb = batch
print("Размерность в train_dataloader:", xb.shape)
print("Размерность в train_dataloader:", yb.shape)