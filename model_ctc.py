import torch
import torch.nn as nn

class BiLSTMEncoder(nn.Module):
    def __init__(self, feat_dim=80, hidden=256, layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=feat_dim,
            hidden_size=hidden,
            num_layers=layers,
            dropout=dropout if layers > 1 else 0.0,
            batch_first=True,
            bidirectional=True,
        )
        self.proj = nn.Linear(2 * hidden, hidden)

    def forward(self, x, lengths):
        # x: [B, T, F]
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)  # [B, T, 2H]
        out = self.proj(out)  # [B, T, H]
        return out

class CTCModel(nn.Module):
    def __init__(self, feat_dim=80, hidden=256, vocab_size=29+1):
        super().__init__()
        self.enc = BiLSTMEncoder(feat_dim, hidden)
        self.head = nn.Linear(hidden, vocab_size)  # vocab includes blank
        self.log_softmax = nn.LogSoftmax(dim=-1)

    def forward(self, feats, lengths):
        enc = self.enc(feats, lengths)         # [B, T, H]
        logits = self.head(enc)                # [B, T, V]
        logp = self.log_softmax(logits)        # [B, T, V]
        return logp.transpose(0, 1), lengths   # [T, B, V], [B]