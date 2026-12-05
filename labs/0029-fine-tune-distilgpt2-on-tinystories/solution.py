# --- cell 1 ---
import math
import random
import time
import torch


def train(model, tokenizer, train_texts, val_texts):
    """Fine-tune `model` on `train_texts` (TinyStories samples).

    Any method works — full fine-tuning, LoRA via `peft`, prefix tuning,
    layer freezing, etc. The validator measures val_loss after your
    training and reports it — you don't need to print anything.

    Args:
        model: AutoModelForCausalLM (distilgpt2), cuda + fp16.
        tokenizer: matching AutoTokenizer.
        train_texts: list[str] -- TinyStories train samples
        val_texts: list[str] -- TinyStories val samples

    Returns:
        The trained model.
    """
    start_time = time.monotonic()
    max_train_seconds = 32.0  # Safe margin for the 60s Run and 120s Submit budgets

    device = next(model.parameters()).device
    orig_dtype = next(model.parameters()).dtype
    use_amp = device.type == "cuda"

    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    max_len = min(getattr(model.config, "n_positions", 1024), 1024)

    # Tokenize once upfront and drop degenerate <2-token samples
    train_ids = [
        ids
        for ids in tokenizer(train_texts, truncation=True, max_length=max_len)["input_ids"]
        if len(ids) >= 2
    ]
    val_ids = [
        ids
        for ids in tokenizer(val_texts, truncation=True, max_length=max_len)["input_ids"]
        if len(ids) >= 2
    ]

    if not train_ids:
        return model

    def make_batch(seqs):
        max_seq = max(len(s) for s in seqs)
        # Pad to a multiple of 8 for T4 Tensor Core efficiency
        if use_amp and max_seq % 8 != 0:
            max_seq = min(max_len, ((max_seq + 7) // 8) * 8)

        bsz = len(seqs)
        input_ids = torch.full((bsz, max_seq), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_seq), dtype=torch.long)
        labels = torch.full((bsz, max_seq), -100, dtype=torch.long)

        for i, seq in enumerate(seqs):
            n = len(seq)
            t = torch.tensor(seq, dtype=torch.long)
            input_ids[i, :n] = t
            attention_mask[i, :n] = 1
            labels[i, :n] = t

        return (
            input_ids.to(device, non_blocking=True),
            attention_mask.to(device, non_blocking=True),
            labels.to(device, non_blocking=True),
        )

    def build_epoch_batches(seqs, batch_size, rng):
        indices = list(range(len(seqs)))
        rng.shuffle(indices)
        mega_size = batch_size * 16
        batches = []
        for start in range(0, len(indices), mega_size):
            chunk = indices[start : start + mega_size]
            chunk.sort(key=lambda idx: len(seqs[idx]))
            for i in range(0, len(chunk), batch_size):
                batches.append([seqs[idx] for idx in chunk[i : i + batch_size]])
        rng.shuffle(batches)
        return batches

    @torch.no_grad()
    def evaluate(seqs, eval_batch_size=32):
        if not seqs:
            return float("inf")
        model.eval()
        subset = sorted(seqs[:512], key=len)
        total_loss = 0.0
        total_tokens = 0
        for i in range(0, len(subset), eval_batch_size):
            input_ids, attention_mask, labels = make_batch(subset[i : i + eval_batch_size])
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.float16, enabled=use_amp
            ):
                loss = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                ).loss
            n_tokens = (labels[:, 1:] != -100).sum().item()
            if n_tokens > 0 and torch.isfinite(loss):
                total_loss += loss.item() * n_tokens
                total_tokens += n_tokens
        model.train()
        return total_loss / total_tokens if total_tokens > 0 else float("inf")

    # Use fp32 master weights + fp16 autocast to avoid fp16 gradient unscaling errors/underflow
    prev_use_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = False
    model.float()
    for p in model.parameters():
        p.requires_grad_(True)
    model.train()

    batch_size = 8 if len(train_ids) < 1500 else 16
    epochs = 3
    lr = 6e-5 if batch_size == 8 else 8e-5

    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if param.ndim < 2 or "bias" in name or "ln_" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.01},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )

    steps_per_epoch = math.ceil(len(train_ids) / batch_size)
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = max(1, int(0.06 * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    rng = random.Random(42)
    best_val_loss = float("inf")
    best_state = None
    timed_out = False

    for _ in range(epochs):
        batches = build_epoch_batches(train_ids, batch_size, rng)
        for batch_seqs in batches:
            if time.monotonic() - start_time >= max_train_seconds:
                timed_out = True
                break

            input_ids, attention_mask, labels = make_batch(batch_seqs)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=device.type, dtype=torch.float16, enabled=use_amp
            ):
                loss = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                ).loss

            scale_before = scaler.get_scale() if use_amp else 1.0
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            if not use_amp or scaler.get_scale() >= scale_before:
                scheduler.step()

        if val_ids:
            val_loss = evaluate(val_ids)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {
                    k: v.detach().to(device="cpu", dtype=orig_dtype).clone()
                    for k, v in model.state_dict().items()
                }
        if timed_out:
            break

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)

    del optimizer, scaler
    model.config.use_cache = prev_use_cache
    model.to(device=device, dtype=orig_dtype)
    model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return model