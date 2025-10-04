import torch
import torchaudio

class LogMelSpec(torch.nn.Module):
    def __init__(self, sample_rate=16000, n_mels=80, n_fft=400, win_length=400, hop_length=160, f_min=0.0, f_max=None):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            f_min=f_min,
            f_max=f_max,
            n_mels=n_mels,
            power=2.0,
            norm=None,
            mel_scale="htk",
        )
        self.amp2db = torchaudio.transforms.AmplitudeToDB(stype="power")

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        # wav: [T] or [1,T], float32, in [-1, 1]
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        feats = self.mel(wav)              # [1, n_mels, frames]
        feats_db = self.amp2db(feats + 1e-10)
        feats_db = feats_db.transpose(1, 2)  # [1, frames, n_mels]
        return feats_db.squeeze(0)           # [frames, n_mels]

def cmvn(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    # Per-utterance mean/var norm
    m = x.mean(dim=0, keepdim=True)
    s = x.std(dim=0, keepdim=True)
    return (x - m) / (s + eps)

class SpecAugment(torch.nn.Module):
    def __init__(self, freq_masks=2, time_masks=2, freq_width=27, time_width=40):
        super().__init__()
        self.fmask = torchaudio.transforms.FrequencyMasking(freq_width)
        self.tmask = torchaudio.transforms.TimeMasking(time_width)
        self.fm = freq_masks
        self.tm = time_masks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [T, F]
        x = x.transpose(0, 1)  # [F, T]
        for _ in range(self.fm):
            x = self.fmask(x)
        x = x.transpose(0, 1)  # [T, F]
        for _ in range(self.tm):
            x = self.tmask(x.transpose(0, 1)).transpose(0, 1)
        return x