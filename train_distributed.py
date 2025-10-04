import os

# NotImplementedError: The operator 'aten::_ctc_loss' is not currently implemented for the MPS device. 
# If you want this op to be considered for addition please comment on https://github.com/pytorch/pytorch/issues/141287 and mention use-case, 
# that resulted in missing op as well as commit hash a1cb3cc05d46d198467bebbb6e8fba50a325d4e7. 
# As a temporary fix, you can set the environment variable `PYTORCH_ENABLE_MPS_FALLBACK=1` to use the CPU as a fallback for this op. 
# WARNING: this will be slower than running natively on MPS.
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import argparse
import random
import numpy as np
from contextlib import nullcontext
from tqdm import tqdm
import wandb as wb

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from data import LibriSpeechCTCDataset, ctc_collate
from tokenizer import CharTokenizer
from model_ctc import CTCModel

torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")  # allows TF32/fast matmul on Hopper


# =============== DDP ===============

def setup_ddp(backend="nccl"):
    # torchrun sets these env vars
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    if backend == "nccl" and not torch.cuda.is_available():
        backend = "gloo"

    dist.init_process_group(backend=backend, init_method="env://")
    torch.cuda.set_device(local_rank) if torch.cuda.is_available() else None
    return rank, local_rank, world_size

def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()

def is_main_process():
    return (not dist.is_initialized()) or (dist.get_rank() == 0)

def set_seed(seed: int, rank: int = 0):
    seed = seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =============== Train ===============

def save_ckpt(state, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)

def grad_norm(model):
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += (p.grad.detach().data.norm(2)**2).item()
    return total ** 0.5

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, default=os.path.expanduser("~/data/LibriSpeech"))
    ap.add_argument("--train_subset", type=str, default="train-clean-100")
    ap.add_argument("--valid_subset", type=str, default="dev-clean")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--backend", type=str, default="nccl", choices=["nccl", "gloo"])
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--exp_dir", type=str, default="./exp_ctc_bilstm")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--wandb_project", type=str, default="ctc-minilab")
    ap.add_argument("--wandb_run", type=str, default=None)
    args = ap.parse_args()

    # =============== DDP Init ===============
    rank, local_rank, world_size = setup_ddp(backend=args.backend)
    set_seed(args.seed, rank)
    device = torch.device(f"cuda: {local_rank}") if torch.cuda.is_available() else torch.device("cpu")
    amp_enabled = torch.cuda.is_available()

    # =============== WANDB Init ===============
    if is_main_process():
        wb.init(
            project=args.wandb_project, 
            name=args.wandb_run, 
            config={**vars(args), "architecture": "CTC-BiLSTM"}
        )
    
    # =============== Data Loaders ===============
    tok = CharTokenizer.default()
    train_ds = LibriSpeechCTCDataset(args.data_root, args.train_subset, tok, specaugment=True, download=False)
    valid_ds = LibriSpeechCTCDataset(args.data_root, args.valid_subset, tok, specaugment=False, download=False)

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank)
    valid_sampler = DistributedSampler(valid_ds, num_replicas=world_size, rank=rank)

    train_dl = DataLoader(
        train_ds, 
        batch_size=args.batch_size, 
        shuffle=False,
        num_workers=args.num_workers, 
        collate_fn=ctc_collate,
        sampler=train_sampler
    )
    valid_dl = DataLoader(
        valid_ds, 
        batch_size=args.batch_size, 
        shuffle=False,
        num_workers=args.num_workers, 
        collate_fn=ctc_collate,
        sampler=valid_sampler
    )

    model = CTCModel(feat_dim=80, hidden=256, vocab_size=len(tok.idx2sym)).to(device)
    model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None, find_unused_parameters=False)
    
    ctc_loss = nn.CTCLoss(blank=tok.blank_id, zero_infinity=True)
    lr = args.lr * world_size
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler(device=device, enabled=amp_enabled)

    # =============== Train loop ===============
    best_val = 1e9
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss_local = 0.0
        train_sampler.set_epoch(epoch)
        valid_sampler.set_epoch(epoch)
        if is_main_process():
            pbar = tqdm(total=len(train_dl), desc=f"Epoch {epoch} [train]", leave=False)
        
        for step_id, batch in enumerate(train_dl):
            feats = batch["feats"].to(device, non_blocking=True)
            input_lengths = batch["input_lengths"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            target_lengths = batch["target_lengths"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with (torch.amp.autocast(device_type=device.type, enabled=amp_enabled) if amp_enabled else nullcontext()):
                logp, out_lens = model(feats, input_lengths)  # [T,B,V], [B]
                loss = ctc_loss(logp, targets, out_lens, target_lengths)
            
            scaler.scale(loss).backward()
            gn = grad_norm(model)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            total_loss_local += loss.item()
            global_step += 1
            
            if is_main_process():
                wb.log({"train/loss_step": loss.item(), "train/grad_norm": gn, "train/step": global_step})
            

        # average train loss across processes
        total_loss_tensor = torch.tensor([total_loss_local], device=device)
        dist.all_reduce(total_loss_tensor, op=dist.ReduceOp.SUM)
        avg_train = (total_loss_tensor.item() / world_size) / max(1, len(train_dl))

        model.eval()
        val_loss_local = 0.0
        with torch.no_grad():
            for batch in valid_dl:
                feats = batch["feats"].to(device, non_blocking=True)
                input_lengths = batch["input_lengths"].to(device, non_blocking=True)
                targets = batch["targets"].to(device, non_blocking=True)
                target_lengths = batch["target_lengths"].to(device, non_blocking=True)
                with (torch.amp.autocast(device_type=device.type, enabled=amp_enabled) if amp_enabled else nullcontext()):
                    logp, out_lens = model(feats, input_lengths)
                    loss = ctc_loss(logp, targets, out_lens, target_lengths)
                val_loss_local += loss.item()

        val_loss_tensor = torch.tensor([val_loss_local], device=device)
        dist.all_reduce(val_loss_tensor, op=dist.ReduceOp.SUM)
        val_loss = (val_loss_tensor.item() / world_size) / max(1, len(valid_dl))

        if is_main_process():
            wb.log({"train/loss_epoch": avg_train, "valid/loss_epoch": val_loss, "epoch": epoch})
            print(f"Epoch {epoch}: train_ctc={avg_train:.3f}  valid_ctc={val_loss:.3f}")

        if is_main_process() and val_loss < best_val:
            best_val = val_loss
            ckpt_path = os.path.join(args.exp_dir, "best.pt")
            # unwrap model for state_dict
            state_dict = model.module.state_dict() if isinstance(model, DDP) else model.state_dict()
            save_ckpt({"model": state_dict, "tokenizer": tok.idx2sym}, ckpt_path)
        
        if is_main_process():
            wb.log({"valid/best_loss": best_val, "epoch": epoch})
        
        dist.barrier()  # keep all ranks in sync before next epoch

    if is_main_process():
        wb.finish()
    
    cleanup_ddp()

if __name__ == "__main__":
    main()