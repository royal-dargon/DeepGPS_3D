#!/usr/bin/env python
"""
Minimal DDPM training script (feasibility check only)
- Relies solely on preprocessed sequence embeddings (npz); no online encoding
- Uses the minimal data pipeline (nuc, pro, seq_emb)
- Retains basic single-machine / distributed support
"""
import os
import sys
import json
import time
import logging
from typing import Dict, Tuple
import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from torch.amp import GradScaler, autocast
from tqdm import tqdm

# Project root
sys.path.append(os.path.abspath(os.path.dirname(os.path.dirname(__file__))))

from src.config import (
    TRAIN_CONFIG,
    PROCESSED_DATA_PATH,
    MODELS_PATH,
    MODEL_CONFIG,
)
from src.data.dataset import ProteinDataset
from src.model.diffusion import get_diffusion_model


def setup_logging(log_dir: str) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger('train')
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    ch = logging.StreamHandler(); ch.setFormatter(fmt); ch.setLevel(logging.INFO)
    fh = logging.FileHandler(os.path.join(log_dir, f'train_{time.strftime("%Y%m%d_%H%M%S")}.log'))
    fh.setFormatter(fmt); fh.setLevel(logging.INFO)
    logger.handlers = []
    logger.addHandler(ch); logger.addHandler(fh)
    return logger


def setup_distributed() -> Tuple[bool, int, int, int]:
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend='nccl', timeout=datetime.timedelta(hours=2))
        return True, rank, world_size, local_rank
    return False, 0, 1, 0


def train_epoch(
    diffusion_model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    step: int,
    writer: SummaryWriter = None,
    use_amp: bool = True,
    clip_grad_norm: float = 1.0,
    logger: logging.Logger = None,
    is_distributed: bool = False,
    rank: int = 0,
    grad_accum_steps: int = 1,
) -> int:
    diffusion_model.train()

    scaler = GradScaler('cuda') if use_amp else None
    progress = tqdm(train_loader, desc=f'Epoch {epoch}') if (not is_distributed or rank == 0) else train_loader

    running_loss = 0.0
    batches = 0

    optimizer.zero_grad(set_to_none=True)

    for batch_idx, batch in enumerate(progress):
        nuclei = batch['nuclei'].to(device)
        protein = batch['protein'].to(device)
        seq_emb = batch.get('seq_emb', None)
        if seq_emb is not None:
            seq_emb = seq_emb.to(device)

        if use_amp:
            with autocast('cuda'):
                outputs = diffusion_model(protein, seq_emb, nuclei=nuclei)
                loss = outputs['loss'] / max(1, grad_accum_steps)
            scaler.scale(loss).backward()
            # step when accumulation boundary or last batch
            should_step = ((batch_idx + 1) % grad_accum_steps == 0)
            if should_step:
                if clip_grad_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(diffusion_model.parameters(), clip_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        else:
            outputs = diffusion_model(protein, seq_emb, nuclei=nuclei)
            loss = outputs['loss'] / max(1, grad_accum_steps)
            loss.backward()
            should_step = ((batch_idx + 1) % grad_accum_steps == 0)
            if should_step:
                if clip_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(diffusion_model.parameters(), clip_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        running_loss += (outputs['loss'].item())
        batches += 1
        step += 1

        if not is_distributed or rank == 0:
            avg = running_loss / batches
            if isinstance(progress, tqdm):
                progress.set_postfix({'loss': f'{avg:.4f}'})
            if writer is not None:
                writer.add_scalar('train/loss', outputs['loss'].item(), step)

    # Flush remaining accumulated gradients to keep ranks synchronized
    if grad_accum_steps > 1 and (batches % grad_accum_steps) != 0:
        if use_amp:
            if clip_grad_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(diffusion_model.parameters(), clip_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        else:
            if clip_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(diffusion_model.parameters(), clip_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    if logger and (not is_distributed or rank == 0):
        logger.info(f'Epoch {epoch} - Train Loss: {running_loss / max(1, batches):.6f}')

    return step


def evaluate(
    diffusion_model: nn.Module,
    val_loader: torch.utils.data.DataLoader,
    device: torch.device,
    epoch: int,
    writer: SummaryWriter = None,
    logger: logging.Logger = None,
    is_distributed: bool = False,
    rank: int = 0,
) -> float:
    diffusion_model.eval()

    total = 0.0
    batches = 0
    progress = tqdm(val_loader, desc=f'Validate Epoch {epoch}') if (not is_distributed or rank == 0) else val_loader

    with torch.no_grad():
        for batch in progress:
            protein = batch['protein'].to(device)
            seq_emb = batch.get('seq_emb', None)
            if seq_emb is not None:
                seq_emb = seq_emb.to(device)
            nuclei = batch['nuclei'].to(device)
            outputs = diffusion_model(protein, seq_emb, nuclei=nuclei)
            loss = outputs['loss']
            total += loss.item()
            batches += 1
            if not is_distributed or rank == 0:
                if isinstance(progress, tqdm):
                    progress.set_postfix({'val_loss': f'{total / batches:.4f}'})

    avg = total / max(1, batches)
    if writer is not None and (not is_distributed or rank == 0):
        writer.add_scalar('val/loss', avg, epoch)
    if logger and (not is_distributed or rank == 0):
        logger.info(f'Epoch {epoch} - Validation Loss: {avg:.6f}')
    return avg


def main() -> None:
    # Distributed
    is_distributed, rank, world_size, local_rank = setup_distributed()
    args_config = TRAIN_CONFIG

    device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')

    # Logging / output
    log_dir = os.path.join(MODELS_PATH, 'logs'); os.makedirs(log_dir, exist_ok=True)
    ckpt_dir = os.path.join(MODELS_PATH, 'checkpoints'); os.makedirs(ckpt_dir, exist_ok=True)
    tb_dir = os.path.join(MODELS_PATH, 'tensorboard'); os.makedirs(tb_dir, exist_ok=True)

    logger = setup_logging(log_dir) if (not is_distributed or rank == 0) else None
    if logger:
        logger.info(f'Distributed: {is_distributed}, world_size={world_size}, rank={rank}')
        logger.info(f'Device: {device}')
        logger.info(f'Config: {json.dumps(args_config, ensure_ascii=False)}')

    # Data
    from src.data.dataset import ProteinDataset, split_dataset
    train_loader, val_loader, _ = split_dataset(
        processed_data_path=PROCESSED_DATA_PATH,
        train_ratio=args_config['train_ratio'],
        val_ratio=args_config['val_ratio'],
        test_ratio=args_config['test_ratio'],
        seed=args_config['seed'],
    )

    # DDP sampler (training only)
    if is_distributed:
        train_sampler = DistributedSampler(train_loader.dataset, num_replicas=world_size, rank=rank)
        train_loader = torch.utils.data.DataLoader(
            train_loader.dataset,
            batch_size=args_config['batch_size'],
            shuffle=False,
            sampler=train_sampler,
            num_workers=args_config['num_workers'],
            pin_memory=True,
            drop_last=True,
        )

    if logger:
        logger.info(f'Number of training samples: {len(train_loader.dataset)}')
        logger.info(f'Number of validation samples: {len(val_loader.dataset)}')

    # Model
    diffusion_model = get_diffusion_model().to(device)
    if is_distributed:
        diffusion_model = DDP(diffusion_model, device_ids=[local_rank])

    # Optimizer
    optimizer = optim.AdamW(diffusion_model.parameters(), lr=args_config['lr'], weight_decay=0.01)

    # Training state
    start_epoch = 0
    step = 0
    best_val = float('inf')

    writer = SummaryWriter(tb_dir) if (not is_distributed or rank == 0) else None
    if logger:
        logger.info('Starting training...')

    for epoch in range(start_epoch, args_config['epochs']):
        if is_distributed:
            train_loader.sampler.set_epoch(epoch)
        step = train_epoch(
            diffusion_model,
            train_loader,
            optimizer,
            device,
            epoch,
            step,
            writer,
            use_amp=True,
            clip_grad_norm=1.0,
            logger=logger,
            is_distributed=is_distributed,
            rank=rank,
            grad_accum_steps=args_config['grad_accum_steps'],
        )

        if (epoch + 1) % args_config['eval_interval'] == 0:
            if not is_distributed or rank == 0:
                # Use underlying module to avoid DDP collectives during eval on single rank
                eval_model = diffusion_model.module if isinstance(diffusion_model, DDP) else diffusion_model
                val = evaluate(
                    eval_model,
                    val_loader,
                    device,
                    epoch,
                    writer,
                    logger,
                    is_distributed=is_distributed,
                    rank=rank,
                )
                if val < best_val:
                    best_val = val
                    if logger:
                        logger.info(f'New best validation loss: {best_val:.6f}, saving...')
                    state = {
                        'epoch': epoch,
                        'step': step,
                        'models': {'diffusion': (diffusion_model.module if isinstance(diffusion_model, DDP) else diffusion_model).state_dict()},
                        'optimizers': {'diffusion': optimizer.state_dict()},
                    }
                    torch.save(state, os.path.join(ckpt_dir, 'best_model.pth'))
            if is_distributed:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                dist.barrier()

        if (epoch + 1) % args_config['save_interval'] == 0:
            if not is_distributed or rank == 0:
                state = {
                    'epoch': epoch,
                    'step': step,
                    'models': {'diffusion': diffusion_model.module if isinstance(diffusion_model, DDP) else diffusion_model},
                    'optimizers': {'diffusion': optimizer.state_dict()},
                }
                torch.save(state, os.path.join(ckpt_dir, f'checkpoint_epoch_{epoch}.pth'))
            if is_distributed:
                dist.barrier()

    if logger:
        logger.info('Training complete!')
        logger.info(f'Best validation loss: {best_val:.6f}')
    if writer is not None:
        writer.close()


if __name__ == '__main__':
    main()
