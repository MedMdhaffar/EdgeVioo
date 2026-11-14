from torch.utils.data import DataLoader
import torch.optim as optim
import torch
import time
import numpy as np
import random
from pathlib import Path
from model import Model
from dataset import Dataset
from train import train
from test import test
import option


def parse_args(argv=None):
    """Share entry-point defaults without editing option.py or overriding CLI names."""
    option.parser.set_defaults(model_name='cfa_hlgatt')
    return option.parser.parse_args(argv)


def select_device(gpus):
    """An explicit GPU request must resolve to an available CUDA index."""
    if gpus == -1:
        return torch.device('cpu')
    if gpus < 0:
        raise ValueError('GPU index must be -1 (CPU) or nonnegative')
    if not torch.cuda.is_available():
        raise RuntimeError(f'CUDA device {gpus} requested, but CUDA is unavailable; '
                           'use --gpus -1 for CPU')
    count = torch.cuda.device_count()
    if gpus >= count:
        raise ValueError(f'CUDA device {gpus} requested, but only {count} devices '
                         f'are available (valid indices: 0 through {count - 1})')
    return torch.device(f'cuda:{gpus}')


def checkpoint_path(args, epoch=None):
    """Training/inference share ./ckpt and the effective model name by default."""
    suffix = '' if epoch is None else str(epoch)
    return Path(getattr(args, 'checkpoint_dir', './ckpt')) / f'{args.model_name}{suffix}.pkl'


def effective_config(args):
    """Include otherwise implicit Model defaults in experiment/artifact metadata."""
    model_defaults = {
        'feature_size': 1152, 'num_classes': 1,
        'cfa_dim': 512, 'cfa_heads': 8, 'prefix_size': 64,
        'bottleneck_size': 256, 'dropout': 0.1, 'hyperbolic_dim': 32,
        'leaky_relu_slope': -2., 'classifier_epsilon': 2.,
        'max_tangent_norm': 5., 'curvature': -1.,
    }
    return {
        'architecture': 'cfa_hlgatt',
        'model_settings': {name: getattr(args, name, default)
                           for name, default in model_defaults.items()},
        'geometry_precision': 'float64',
        'training_settings': {
            'optimizer': 'Adam', 'lr': args.lr, 'weight_decay': 0.,
            'scheduler': 'MultiStepLR', 'milestones': [10], 'gamma': 0.1,
            'is_topk': True, 'mil_pooling': 'mean of top-k valid logits',
            'mil_k': 'min(L, L // 16 + 1)', 'loss': 'BCEWithLogits',
            'compile_model': getattr(args, 'compile_model', False),
            'batch_size': args.batch_size, 'max_seqlen': args.max_seqlen,
            'max_epoch': args.max_epoch, 'evaluation_crops': 5,
        },
        'evaluation_metric': 'trapezoidal PR-AUC',
    }


def save_checkpoint(model, path):
    """Save the eager state only; never overwrite an existing checkpoint."""
    with path.open('xb') as file:
        torch.save(model.state_dict(), file)


def init_wandb(args, model):
    if args.wandb_mode == 'disabled':
        return None, None

    try:
        import wandb
    except ImportError as error:
        raise RuntimeError(
            'Weights & Biases logging was requested, but wandb is not installed. '
            'Install it with: pip install wandb'
        ) from error

    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_run_name or args.model_name,
        mode=args.wandb_mode,
        config={**vars(args), **effective_config(args)},
        job_type='train',
        tags=[args.dataset_name, args.modality],
    )
    if args.wandb_watch:
        run.watch(model, log='all', log_freq=100)
    return wandb, run


def setup_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def make_profiler(args, device=None):
    if args.profile_steps <= 0:
        raise ValueError('--profile-steps must be positive')
    profile_dir = Path(args.profile_dir)
    profile_dir.mkdir(parents=True, exist_ok=True)
    device = select_device(args.gpus) if device is None else device
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == 'cuda':
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    return torch.profiler.profile(
        activities=activities,
        schedule=torch.profiler.schedule(
            wait=1,
            warmup=1,
            active=args.profile_steps,
            repeat=1,
        ),
        on_trace_ready=torch.profiler.tensorboard_trace_handler(
            str(profile_dir), worker_name='xdviodet'
        ),
        record_shapes=True,
        profile_memory=True,
        with_flops=True,
    )

def main(args=None):
    """Run training; args.compile_model defaults to False (eager).

    Programmatic callers may set compile_model=True and Model's optional
    architecture attributes on args. Compilation failures propagate directly.
    No seed is configured by the existing CLI, so no new seeding policy is used.
    """
    args = parse_args() if args is None else args
    device = select_device(args.gpus)
    output_paths = [checkpoint_path(args)] + [
        checkpoint_path(args, epoch) for epoch in range(2, args.max_epoch, 2)
    ]
    for path in output_paths:
        if path.exists():
            raise FileExistsError(f'Refusing to overwrite checkpoint: {path}. '
                                  'Choose a new --model-name or checkpoint_dir.')
    checkpoint_path(args).parent.mkdir(parents=True, exist_ok=True)
    train_loader = DataLoader(Dataset(args, test_mode=False),
                              batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True,
                              drop_last=True)
    test_loader = DataLoader(Dataset(args, test_mode=True),
                              batch_size=5, shuffle=False,
                              num_workers=args.workers, pin_memory=True)
    torch.set_float32_matmul_precision("high")

    eager_model = Model(args).to(device)
    training_model = (torch.compile(eager_model)
                      if getattr(args, 'compile_model', False) else eager_model)

    wandb, wandb_run = init_wandb(args, eager_model)

    for name, value in eager_model.named_parameters():
        print(name)
    optimizer = optim.Adam((p for p in eager_model.parameters() if p.requires_grad),
                           lr=args.lr, weight_decay=0.000)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[10], gamma=0.1)
    criterion = None  # Compatibility argument; CLAS implements BCE-with-logits.

    is_topk = True
    gt = np.load(args.gt)
    try:
        pr_auc = test(test_loader, eager_model, device, gt)
        print('Random initialization: PR-AUC (trapezoidal):{:.4}\n'.format(pr_auc))
        if wandb_run is not None:
            wandb_run.log({'epoch': -1, 'test/pr_auc': pr_auc})
        for epoch in range(args.max_epoch):
            st = time.time()
            if args.profile and epoch == 0:
                with make_profiler(args, device) as profiler:
                    train_metrics = train(
                        train_loader, training_model, optimizer, criterion,
                        device, is_topk, profiler=profiler
                    )
                print(profiler.key_averages().table(
                    sort_by=('self_cuda_time_total' if device.type == 'cuda'
                             else 'self_cpu_time_total'), row_limit=25
                ))
                print('Profiler trace written to: {}'.format(
                    Path(args.profile_dir).resolve()
                ))
            else:
                train_metrics = train(
                    train_loader, training_model, optimizer, criterion,
                    device, is_topk
                )
            if epoch % 2 == 0 and not epoch == 0:
                save_checkpoint(eager_model, checkpoint_path(args, epoch))

            pr_auc = test(test_loader, eager_model, device, gt)
            epoch_seconds = time.time() - st
            print(
                'Epoch {0}/{1}: loss:{2:.4}; PR-AUC (trapezoidal):{3:.4}; '
                'time:{4:.1f}s\n'.format(
                    epoch,
                    args.max_epoch,
                    train_metrics['train/total_loss'],
                    pr_auc,
                    epoch_seconds,
                )
            )

            if wandb_run is not None:
                wandb_run.log({
                    'epoch': epoch,
                    **train_metrics,
                    'test/pr_auc': pr_auc,
                    'train/learning_rate': optimizer.param_groups[0]['lr'],
                    'system/epoch_seconds': epoch_seconds,
                })
            scheduler.step()

        final_checkpoint = checkpoint_path(args)
        save_checkpoint(eager_model, final_checkpoint)

        if wandb_run is not None:
            wandb_run.summary['final/pr_auc'] = pr_auc
            if args.wandb_log_model:
                artifact = wandb.Artifact(
                    name=args.model_name,
                    type='model',
                    metadata={
                        **effective_config(args),
                        'modality': args.modality,
                        'feature_size': args.feature_size,
                        'dataset': args.dataset_name,
                    },
                )
                artifact.add_file(str(final_checkpoint))
                wandb_run.log_artifact(artifact, aliases=['final'])
    finally:
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == '__main__':
    torch.multiprocessing.set_start_method('spawn')
    main()
