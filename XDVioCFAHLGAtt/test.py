from sklearn.metrics import auc, precision_recall_curve
import numpy as np
import torch

def test(dataloader, model, device, gt):
    """Return scalar trapezoidal PR-AUC (not average_precision_score).

    Each batch must contain one video's five crops in original snippet order.
    All snippets are valid; crop probabilities are averaged before expanding
    each snippet to 16 frame scores. Ground truth must follow the same order.
    """
    with torch.no_grad():
        model.eval()
        predictions = []
        for input in dataloader:
            if input.ndim != 3 or input.shape[0] != 5 or input.shape[2] != 1152:
                raise ValueError('Five-crop evaluation requires [5,T,1152] per video')
            if input.shape[1] == 0:
                raise ValueError('Evaluation video has no snippets')
            input = input.float().to(device, non_blocking=True)
            logits = model(inputs=input, seq_len=None)
            if logits.shape != (5, input.shape[1], 1):
                raise ValueError('Model must return anomaly logits shaped [5,T,1]')
            snippet_scores = logits.sigmoid().squeeze(-1).mean(dim=0)
            predictions.append(snippet_scores)

        if not predictions:
            raise ValueError('The evaluation data loader produced no videos')
        frame_scores = np.repeat(torch.cat(predictions).cpu().numpy(), 16)
        gt = np.asarray(gt)
        if gt.ndim != 1:
            raise ValueError('Ground truth must be a one-dimensional frame-label array')
        if len(frame_scores) != len(gt):
            raise ValueError(
                f'Prediction/ground-truth length mismatch: {len(frame_scores)} '
                f'frame scores versus {len(gt)} labels (16 frames per snippet)'
            )
        precision, recall, _ = precision_recall_curve(gt, frame_scores)
        return float(auc(recall, precision))
