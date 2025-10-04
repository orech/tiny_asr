import os
# Set environment variable BEFORE importing torch
# os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import argparse
from datetime import datetime
import torch
import torchaudio
import torch.nn as nn
import torch.multiprocessing as mp
from torch.utils.data import DataLoader
from data import LibriSpeechCTCDataset, ctc_collate
from tokenizer import CharTokenizer
from model_ctc import CTCModel
from tqdm import tqdm
import wandb as wb


# ---- speed & stability toggles (set BEFORE creating datasets/dataloaders) ----
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")   # enables TF32 fast matmul on Hopper
torchaudio.set_audio_backend("soundfile")    # needs `pip install soundfile`


# NotImplementedError: The operator 'aten::_ctc_loss' is not currently implemented for the MPS device. 
# If you want this op to be considered for addition please comment on https://github.com/pytorch/pytorch/issues/141287 and mention use-case, 
# that resulted in missing op as well as commit hash a1cb3cc05d46d198467bebbb6e8fba50a325d4e7. 
# As a temporary fix, you can set the environment variable `PYTORCH_ENABLE_MPS_FALLBACK=1` to use the CPU as a fallback for this op. 
# WARNING: this will be slower than running natively on MPS.

def save_ckpt(path, model_state, tok_idx2sym, optimizer_state=None, epoch=0, best_val=float("inf")):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "model": model_state,
        "optimizer": optimizer_state,
        "epoch": epoch,
        "best_val": best_val,
        "tokenizer": tok_idx2sym,   # for reference
    }, path)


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
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--exp_dir", type=str, default="./exp_ctc_bilstm")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--wandb_project", type=str, default="ctc-minilab")
    ap.add_argument("--wandb_run", type=str, default=None)
    args = ap.parse_args()

    wb.init(
        project=args.wandb_project, 
        name=args.wandb_run, 
        config={**vars(args), "architecture": "CTC-BiLSTM"}
    )

    tok = CharTokenizer.default()
    train_ds = LibriSpeechCTCDataset(args.data_root, args.train_subset, tok, specaugment=True, download=False)
    valid_ds = LibriSpeechCTCDataset(args.data_root, args.valid_subset, tok, specaugment=False)

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.num_workers, collate_fn=ctc_collate)
    valid_dl = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers, collate_fn=ctc_collate)

    model = CTCModel(feat_dim=80, hidden=256, vocab_size=len(tok.idx2sym)).to(args.device)
    ctc_loss = nn.CTCLoss(blank=tok.blank_id, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    best_val = 1e9
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for step_id, batch in enumerate(tqdm(train_dl, desc=f"Epoch {epoch} [train]")):
            feats = batch["feats"].to(args.device)
            input_lengths = batch["input_lengths"].to(args.device)
            targets = batch["targets"].to(args.device)
            target_lengths = batch["target_lengths"].to(args.device)

            opt.zero_grad(set_to_none=True)
            logp, out_lens = model(feats, input_lengths)  # [T,B,V], [B]
            loss = ctc_loss(logp, targets, out_lens, target_lengths)
            loss.backward()
            
            gn = grad_norm(model)
            wb.log({"train/loss_step": loss.item(), "train/grad_norm": gn, "train/step": step_id + epoch * len(train_dl)})
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            total += loss.item()
        avg_train = total / max(1, len(train_dl))

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in tqdm(valid_dl, desc=f"Epoch {epoch} [valid]"):
                feats = batch["feats"].to(args.device)
                input_lengths = batch["input_lengths"].to(args.device)
                targets = batch["targets"].to(args.device)
                target_lengths = batch["target_lengths"].to(args.device)
                logp, out_lens = model(feats, input_lengths)
                val_loss += ctc_loss(logp, targets, out_lens, target_lengths).item()
        val_loss /= max(1, len(valid_dl))

        wb.log({"train/loss_epoch": avg_train, "valid/loss_epoch": val_loss, "epoch": epoch})

        print(f"Epoch {epoch}: train_ctc={avg_train:.3f}  valid_ctc={val_loss:.3f}")
        # Always save a rolling 'last.pt'
        save_ckpt(
            os.path.join(args.exp_dir, f"epoch_{epoch}_last.pt"),
            model.state_dict(), tok.idx2sym, optimizer_state=opt.state_dict(),
            epoch=epoch, best_val=best_val
        )
        if val_loss < best_val:
            best_val = val_loss
            save_ckpt(
                os.path.join(args.exp_dir, f"best.pt"),
                model.state_dict(), tok.idx2sym, optimizer_state=opt.state_dict(),
                epoch=epoch, best_val=best_val
            )
        wb.log({"valid/best_loss": best_val, "epoch": epoch})

    wb.finish()

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()