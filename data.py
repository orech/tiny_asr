from typing import List, Tuple, Dict
import torch
import torchaudio
from torch.utils.data import Dataset
from tokenizer import CharTokenizer
from features import LogMelSpec, cmvn, SpecAugment

class LibriSpeechCTCDataset(Dataset):
    def __init__(self, root: str, subset: str, tokenizer: CharTokenizer, specaugment: bool = True, download: bool =True):
        self.ds = torchaudio.datasets.LIBRISPEECH(root=root, url=subset, download=download)
        self.tok = tokenizer
        self.feat = LogMelSpec()
        self.aug = SpecAugment() if specaugment and ("train" in subset) else None

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx: int):
        wav, sr, transcript, _, _, _, = self.ds[idx]
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, sr, 16000)
        wav = wav.mean(dim=0)  # mono
        wav = wav / (wav.abs().max() + 1e-9)

        feats = self.feat(wav)   # [T, F]
        feats = cmvn(feats)
        if self.aug is not None:
            feats = self.aug(feats)

        target_ids = self.tok.text_to_ids(transcript)
        return feats, torch.tensor(target_ids, dtype=torch.long), transcript

def ctc_collate(batch: List[Tuple[torch.Tensor, torch.Tensor, str]]) -> Dict[str, torch.Tensor]:
    feats_list, targets_list, transcripts = zip(*batch)
    T = [x.shape[0] for x in feats_list]
    F = feats_list[0].shape[1]
    max_T, B = max(T), len(batch)

    feats_pad = torch.zeros(B, max_T, F, dtype=torch.float32)
    for i, x in enumerate(feats_list):
        feats_pad[i, :x.shape[0]] = x

    input_lengths = torch.tensor(T, dtype=torch.long)
    target_lengths = torch.tensor([len(t) for t in targets_list], dtype=torch.long)
    targets = torch.cat(targets_list, dim=0) if len(targets_list) > 0 else torch.tensor([], dtype=torch.long)

    return {
        "feats": feats_pad,                # [B, T, F]
        "input_lengths": input_lengths,    # [B]
        "targets": targets,                # [sum_U]
        "target_lengths": target_lengths,  # [B]
        "transcripts": transcripts,
    }