import torch
import torch.nn.functional as F


def CLAS(logits, label, seq_len, criterion, device, is_topk=True):
    """Binary MIL with baseline-compatible logit pooling, not probability pooling.

    This preserves the baseline objective, rather than claiming exact paper
    loss reproduction. criterion and device remain only for caller compatibility;
    stable BCE-with-logits replaces sigmoid followed by the supplied BCELoss.
    is_topk=False retains the legacy mean-over-valid-logits option.
    Zero-length examples do not contribute; an entirely empty batch is invalid.
    """
    del criterion, device
    if logits.ndim != 3 or logits.shape[-1] != 1 or logits.shape[1] == 0:
        raise ValueError('CLAS requires logits shaped [B,T,1] with T > 0')
    logits = logits.squeeze(-1)
    seq_len = seq_len.to(device=logits.device, dtype=torch.int64)
    nonempty = seq_len > 0
    torch._assert_async(nonempty.any(), 'MIL batch has no valid snippets')
    positions = torch.arange(logits.shape[1], device=logits.device)
    valid = positions.unsqueeze(0) < seq_len.unsqueeze(1)

    if is_topk:
        # Calculate enough candidates for the longest possible sequence, then
        # use a rank mask to retain each sample's original variable k.
        max_k = min(logits.shape[1], logits.shape[1] // 16 + 1)
        masked_logits = logits.masked_fill(~valid, -torch.inf)
        top_values = torch.topk(masked_logits, k=max_k, dim=1, largest=True).values
        sample_k = torch.minimum(seq_len // 16 + 1, seq_len).clamp(max=max_k)
        ranks = torch.arange(max_k, device=logits.device).unsqueeze(0)
        topk_mask = ranks < sample_k.unsqueeze(1)
        instance_logits = top_values.masked_fill(~topk_mask, 0.).sum(1) / sample_k.clamp_min(1)
    else:
        instance_logits = logits.masked_fill(~valid, 0.).sum(1) / seq_len.clamp_min(1)

    label = label.to(device=logits.device, dtype=logits.dtype).reshape(-1)
    # Safe targets for excluded examples avoid NaN * 0 during reduction.
    label = label.masked_fill(~nonempty, 0.)
    losses = F.binary_cross_entropy_with_logits(instance_logits, label, reduction='none')
    return losses.masked_fill(~nonempty, 0.).sum() / nonempty.sum()


def train(dataloader, model, optimizer, criterion, device, is_topk, profiler=None):
    """Train one epoch; return mean classification_loss and equal total_loss.

    criterion is retained for API compatibility; CLAS uses BCE-with-logits.
    """
    running_loss = torch.zeros((), device=device)
    batches = 0

    with torch.set_grad_enabled(True):
        model.train()
        for input, label in dataloader:
            with torch.profiler.record_function('host_to_device'):
                input = input.float().to(device, non_blocking=True)
                label = label.float().to(device, non_blocking=True)
            # Assumes real snippet rows are nonzero and all padding is trailing.
            seq_len = torch.sum(torch.max(torch.abs(input), dim=2)[0] > 0, 1)

            with torch.profiler.record_function('forward_backward_optimizer'):
                logits = model(input, seq_len)
                clsloss = CLAS(logits, label, seq_len, criterion, device, is_topk)

                optimizer.zero_grad(set_to_none=True)
                clsloss.backward()
                optimizer.step()

            running_loss += clsloss.detach()
            batches += 1
            if profiler is not None:
                profiler.step()

    if batches == 0:
        raise RuntimeError('The training data loader produced no batches')

    average_loss = (running_loss / batches).item()
    return {'train/classification_loss': average_loss,
            'train/total_loss': average_loss}
