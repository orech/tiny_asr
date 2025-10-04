import os
import csv
import argparse
import torch
from torch.utils.data import DataLoader, Subset
import torchaudio
import torch.multiprocessing as mp
from data import LibriSpeechCTCDataset, ctc_collate
from tokenizer import CharTokenizer
from model_ctc import CTCModel
from utils import ctc_greedy_decode, wer, cer, average

# ---- speed & stability toggles (set BEFORE creating datasets/dataloaders) ----
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")   # enables TF32 fast matmul on Hopper
torchaudio.set_audio_backend("soundfile")    # needs `pip install soundfile`

def load_ckpt(path, model):
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    return ckpt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, required=True, help="Path to LibriSpeech root")
    ap.add_argument("--subset", type=str, default="dev-clean", help="Eval subset name")
    ap.add_argument("--ckpt", type=str, required=True, help="Checkpoint path (best.pt)")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")))
    ap.add_argument("--max_items", type=int, default=0, help="0 = all items; >0 = truncate dataset")
    ap.add_argument("--print_examples", type=int, default=10, help="How many REF/HYP pairs to print")
    ap.add_argument("--csv_out", type=str, default="", help="Optional CSV to save per-utterance metrics")
    args = ap.parse_args()

    device = torch.device(args.device)
    tok = CharTokenizer.default()

    ds = LibriSpeechCTCDataset(args.data_root, args.subset, tok, specaugment=False)
    if args.max_items and args.max_items > 0:
        ds = Subset(ds, range(min(args.max_items, len(ds))))

    dl = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=ctc_collate,
        pin_memory=(device.type == "cuda"), persistent_workers=(args.num_workers > 0)
    )

    model = CTCModel(feat_dim=80, hidden=256, vocab_size=len(tok.idx2sym)).to(device)
    load_ckpt(args.ckpt, model)
    model.eval()

    all_wers, all_cers = [], []
    rows = []
    printed = 0

    with torch.no_grad():
        for batch in dl:
            feats = batch["feats"].to(device, non_blocking=True)
            input_lengths = batch["input_lengths"].to(device, non_blocking=True)

            # Forward (returns [T,B,V])
            logp, out_lens = model(feats, input_lengths)

            # Greedy CTC collapse
            hyp_ids_batch = ctc_greedy_decode(logp, blank_id=tok.blank_id)
            refs = batch["transcripts"]

            for ref, hyp_ids in zip(refs, hyp_ids_batch):
                hyp = tok.ids_to_text(hyp_ids)
                w = wer(ref, hyp)
                c = cer(ref, hyp)
                all_wers.append(w)
                all_cers.append(c)
                if printed < args.print_examples:
                    print(f"REF: {ref}\nHYP: {hyp}\nWER: {w:.3f}  CER: {c:.3f}\n---")
                    printed += 1
                if args.csv_out:
                    rows.append({"ref": ref, "hyp": hyp, "wer": w, "cer": c})

    avg_wer = average(all_wers)
    avg_cer = average(all_cers)
    print(f"\nSummary over {len(all_wers)} utterances:")
    print(f"  Avg WER: {avg_wer:.3f}")
    print(f"  Avg CER: {avg_cer:.3f}")

    if args.csv_out:
        os.makedirs(os.path.dirname(args.csv_out) or ".", exist_ok=True)
        with open(args.csv_out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["ref", "hyp", "wer", "cer"])
            w.writeheader()
            w.writerows(rows)
        print(f"Saved per-utterance metrics to: {args.csv_out}")

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
