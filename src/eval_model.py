@torch.no_grad()
def validate(model, loader, criterion, device, epoch_num, task=None,
             max_examples=200, print_examples=3):
    """
    Валидация + 3/4 -> 1/4 генерация для ROUGE.
    loader должен отдавать батчи с ключом 'input_ids' (и опционально 'attention_mask' и/или 'labels').
    """
    model.eval()
    total_loss = 0.0
    n_loss_batches = 0

    preds = []
    refs = []
    printed = 0

    # Вспомогательная функция генерации greedy
    def greedy_generate_from_prefix(model, prefix_ids, gen_len, device):
        if gen_len <= 0:
            return []
        if not isinstance(prefix_ids, torch.Tensor):
            prefix = torch.tensor(prefix_ids, dtype=torch.long, device=device).unsqueeze(0)
        else:
            prefix = prefix_ids.to(device).unsqueeze(0) if prefix_ids.dim() == 1 else prefix_ids.to(device)
        generated = prefix.clone()
        for _ in range(gen_len):
            logits = model(generated)                       # (1, L, V)
            next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)  # (1,1)
            generated = torch.cat([generated, next_id], dim=1)
        return generated.squeeze(0).cpu().tolist()

    pad_tok = tokenizer.pad_token_id or tokenizer.eos_token_id

    for batch_idx, batch in enumerate(tqdm(loader, desc=f"Val")):
        input_ids = batch['input_ids'].to(device)                      # (B, S)
        attention_mask = batch.get('attention_mask', None)
        labels = batch.get('labels', None)

        # teacher-forced loss (если есть labels)
        if labels is not None:
            labels = labels.to(device)
            logits = model(input_ids)                  # (B, S, V)
            V = logits.size(-1)
            loss = criterion(logits.view(-1, V), labels.view(-1))
            total_loss += loss.item()
            n_loss_batches += 1
        else:
            # если labels нет — пропускаем loss (но всё равно генерируем)
            logits = None

        # Логирование loss по батчам в ClearML (если есть labels и task)
        if task is not None and labels is not None and batch_idx % 10 == 0:
            current_loss = total_loss / (n_loss_batches if n_loss_batches>0 else 1)
            task.get_logger().report_scalar(
                title="Loss",
                series="Validation Batch",
                iteration=int(epoch_num * len(loader) + batch_idx),
                value=float(current_loss)
            )

        # определяем реальные длины примеров
        if attention_mask is not None:
            lengths = attention_mask.sum(dim=1).cpu().tolist()
        elif labels is not None:
            # labels в формате next-token, но можно оценить длину по ненулевым/не -100 позициям
            lengths = (labels.cpu() != -100).sum(dim=1).tolist()
        else:
            # нет маски и нет labels — считаем полную длину S
            lengths = [input_ids.size(1)] * input_ids.size(0)

        B, S = input_ids.size()
        for i in range(B):
            if len(preds) >= max_examples:
                break

            real_len = int(lengths[i])
            if real_len < 4:
                continue

            cut = max(1, (3 * real_len) // 4)   # индекс, до которого даём префикс
            prefix_ids = input_ids[i, :cut].cpu().tolist()
            ref_tail_ids = input_ids[i, cut:real_len].cpu().tolist()
            gen_len = len(ref_tail_ids)

            # генерируем greedy
            gen_full = greedy_generate_from_prefix(model, prefix_ids, gen_len, device)
            gen_tail = gen_full[len(prefix_ids):] if len(gen_full) > len(prefix_ids) else []

            # декодируем (фильтруем паддинги)
            pred_text = tokenizer.decode([t for t in gen_tail if isinstance(t, int) and t >= 0 and t != pad_tok],
                                        skip_special_tokens=True, clean_up_tokenization_spaces=True)
            ref_text = tokenizer.decode([t for t in ref_tail_ids if isinstance(t, int) and t >= 0 and t != pad_tok],
                                       skip_special_tokens=True, clean_up_tokenization_spaces=True)

            if len(ref_text.strip()) == 0:
                continue

            preds.append(pred_text)
            refs.append(ref_text)

            # печатаем несколько примеров
            if printed < print_examples:
                print("EXAMPLE:")
                print("PREFIX:", tokenizer.decode(prefix_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True))
                print("REF_TAIL:", ref_text)
                print("GEN_TAIL:", pred_text)
                print("----")
                printed += 1

        if len(preds) >= max_examples:
            break

    avg_loss = (total_loss / n_loss_batches) if n_loss_batches > 0 else 0.0
    rouge_scores = rouge.compute(predictions=preds, references=refs) if len(preds) > 0 else {}

    # Логируем средний loss и ROUGE по эпохе в ClearML
    if task is not None:
        task.get_logger().report_scalar(
            title="Loss",
            series="Validation Epoch",
            iteration=int(epoch_num),
            value=float(avg_loss)
        )
        if rouge_scores:
            for metric_name, value in rouge_scores.items():
                task.get_logger().report_scalar(
                    title=f"ROUGE/{metric_name}",
                    series="Validation Epoch",
                    iteration=int(epoch_num),
                    value=float(value)
                )

    return avg_loss, rouge_scores

def evaluate_model(model, test_dataloader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in test_dataloader:
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)
            
            logits = model(input_ids)
            loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
            total_loss += loss.item()
            
            predictions = torch.argmax(logits, dim=-1)
            mask = labels != -100
            correct += (predictions[mask] == labels[mask]).sum().item()
            total += mask.sum().item()
    
    avg_loss = total_loss / len(test_dataloader)
    accuracy = correct / total if total > 0 else 0
    
    return avg_loss, accuracy