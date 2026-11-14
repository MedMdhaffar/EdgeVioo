from torch.utils.data import DataLoader
import torch
import numpy as np
from model import Model
from dataset import Dataset
from test import test
import time
from pathlib import Path
from main import checkpoint_path, parse_args, select_device


def load_checkpoint(model, path, device):
    """Load a plain state dict strictly, allowing only leading wrapper prefixes.

    Matching architecture settings are required: the file contains no metadata.
    weights_only is supported by the project's PyTorch 2.x runtime.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {path}. Use --pretrained-ckpt '
                                'to select a CFA/HLGAtt checkpoint, or train the '
                                'matching --model-name first.')
    state = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(state, dict):
        raise ValueError(f'{path}: expected a plain model state dictionary')
    normalized = {}
    for name, value in state.items():
        while name.startswith(('module.', '_orig_mod.')):
            name = name.split('.', 1)[1]
        if name in normalized:
            raise ValueError(f'{path}: duplicate parameter after prefix removal: {name}')
        normalized[name] = value
    try:
        model.load_state_dict(normalized, strict=True)
    except RuntimeError as error:
        raise RuntimeError(
            f'Checkpoint {path} is incompatible with the configured CFA/HLGAtt '
            'model. Match all training architecture settings; old baseline '
            f'checkpoints cannot initialize this architecture. Details: {error}'
        ) from error


def main(args=None):
    args = parse_args() if args is None else args
    device = select_device(args.gpus)
    model = Model(args).to(device)
    path = args.pretrained_ckpt or checkpoint_path(args)
    load_checkpoint(model, path, device)
    test_loader = DataLoader(Dataset(args, test_mode=True),
                             batch_size=5, shuffle=False,
                             num_workers=args.workers, pin_memory=True)
    gt = np.load(args.gt)
    st = time.time()
    pr_auc = test(test_loader, model, device, gt)
    print('Time:{}'.format(time.time()-st))
    print('PR-AUC (trapezoidal):{:.4}\n'.format(pr_auc))
    return pr_auc


if __name__ == '__main__':
    main()
