import os
import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm
import evaluate
from lstm_model import LSTMNModel
from next_token_dataset import train_dataloader, val_dataloader, test_dataloader
from next_token_dataset import val_gen_dataloader, test_gen_dataloader
from transformers import AutoTokenizer
from clearml import Task

task = Task.init(project_name="LSTM Language Model", task_name="LSTM Training Experiment1")
config = {
    "learning_rate": 1e-4,
    "batch_size": 64, 
    "epochs": 1,
    "embedding_dim": 64,
    "hidden_dim": 128,
    "num_layers": 2,
    "dropout": 0.1,
    "max_grad_norm": 1.0,
    "patience": 3
}
task.connect(config)

tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Используемое устройство:", device)
LR = 1e-4
N_EPOCHS = 3
MODEL_SAVE_PATH = "../models/lstm_simple.pt"
os.makedirs("../models", exist_ok=True)

model = LSTMNModel(input_dim=tokenizer.input_dim, pad_idx=pad_id).to(device)
optimizer = Adam(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss(ignore_index=-100)

rouge = evaluate.load("rouge")


def tokens_to_text(tokens):
    if isinstance(tokens, torch.Tensor):
        toks = tokens.cpu().tolist()
    else:
        toks = list(tokens)
    toks = [t for t in toks if isinstance(t, int) and t >= 0 and t != -100 and t != pad_id]
    return tokenizer.decode(toks, skip_special_tokens=True, clean_up_tokenization_spaces=True)

@torch.no_grad()
def greedy_generate(model, prefix_ids, gen_len, device):
    model.eval()
    if gen_len <= 0:
        return []
    prefix_tensor = torch.tensor(prefix_ids, dtype=torch.long, device=device).unsqueeze(0)
    generated = prefix_tensor.clone()
    for _ in range(gen_len):
        logits = model(generated)
        next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)  
        generated = torch.cat([generated, next_id], dim=1)
    return generated.squeeze(0).cpu().tolist()

def train_one_epoch(model, loader, optimizer, criterion, device, epoch_num, task=None):
    model.train()
    total_loss = 0
    epoch_num = int(epoch_num)
    for batch_idx, batch in enumerate(tqdm(loader, desc="Train")):
        input_ids = batch['input_ids'].to(device)   
        labels = batch['labels'].to(device)     

        optimizer.zero_grad()
        logits = model(input_ids)               
        V = logits.size(-1)
        loss = criterion(logits.view(-1, V), labels.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        
        if task is not None and batch_idx % 10 == 0:
            current_loss = total_loss / (batch_idx + 1)
            task.get_logger().report_scalar(
                title="Loss", 
                series="Train Batch", 
                iteration=epoch_num * len(loader) + batch_idx,
                value=current_loss
            )
    
    avg_loss = total_loss / len(loader)
    
    if task is not None:
        task.get_logger().report_scalar(
            title="Loss",
            series="Train Epoch",
            iteration=epoch_num,
            value=avg_loss
        )
    
    return avg_loss

@torch.no_grad()
def validate_loss(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    for batch in tqdm(loader, desc="Val-loss"):
        input_ids = batch['input_ids'].to(device)
        labels = batch['labels'].to(device)
        logits = model(input_ids)
        V = logits.size(-1)
        loss = criterion(logits.view(-1, V), labels.view(-1))
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(1, n_batches)


@torch.no_grad()
def validate_generation(model, gen_loader, device, max_examples=200, print_examples=3):
    model.eval()
    preds, refs = [], []
    printed = 0
    for batch in tqdm(gen_loader, desc="Val-gen"):
        input_ids = batch['input_ids'].to(device) 
        attention_mask = batch.get('attention_mask', None) 
        lengths = batch.get('lengths', None)                

        B, S = input_ids.size()
        if lengths is not None:
            real_lens = lengths.cpu().tolist()
        elif attention_mask is not None:
            real_lens = attention_mask.sum(dim=1).cpu().tolist()
        else:
            real_lens = [S] * B

        for i in range(B):
            if len(preds) >= max_examples:
                break
            real_len = int(real_lens[i])
            if real_len < 4:
                continue

            cut = max(1, (3 * real_len) // 4)
            prefix_ids = input_ids[i, :cut].cpu().tolist()
            ref_tail_ids = input_ids[i, cut:real_len].cpu().tolist()
            gen_len = len(ref_tail_ids)
            gen_full = greedy_generate(model, prefix_ids, gen_len, device)
            gen_tail = gen_full[len(prefix_ids):] if len(gen_full) > len(prefix_ids) else []

            pred_text = tokens_to_text(gen_tail)
            ref_text = tokens_to_text(ref_tail_ids)
            if len(ref_text.strip()) == 0:
                continue

            preds.append(pred_text)
            refs.append(ref_text)

            if printed < print_examples:
                print("EXAMPLE:")
                print("PREFIX:", tokens_to_text(prefix_ids))
                print("REF_TAIL:", ref_text)
                print("GEN_TAIL:", pred_text)
                print("----")
                printed += 1

        if len(preds) >= max_examples:
            break

    rouge_scores = rouge.compute(predictions=preds, references=refs) if len(preds) > 0 else {}
    return rouge_scores


print("Начинаем обучение...")
for epoch in range(1, N_EPOCHS + 1):
    print(f"\n===== Epoch {epoch}/{N_EPOCHS} =====")
    train_loss = train_one_epoch(model, train_dataloader, optimizer, criterion, device, epoch)
    print(f"Train loss: {train_loss:.4f}")

    val_loss = validate_loss(model, val_dataloader, criterion, device)
    print(f"Val loss:   {val_loss:.4f}")

    rouge_scores = validate_generation(model, val_gen_dataloader, device, max_examples=200, print_examples=3)
    if rouge_scores:
        print("Val ROUGE:", {k: float(v) for k, v in rouge_scores.items()})
    else:
        print("Val ROUGE: no examples")
    try:
        task.get_logger().report_scalar(title="Loss", series="Train", iteration=int(epoch), value=float(train_loss))
        task.get_logger().report_scalar(title="Loss", series="Val", iteration=int(epoch), value=float(val_loss))
        for metric_name, value in (rouge_scores or {}).items():
            task.get_logger().report_scalar(title=f"ROUGE/{metric_name}", series="Val", iteration=int(epoch), value=float(value))
    except Exception as e:
        print("ClearML logging skipped (error):", e)

torch.save(model.state_dict(), MODEL_SAVE_PATH)
print(f"Saved final model to {MODEL_SAVE_PATH}")

