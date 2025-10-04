from dataclasses import dataclass

# Character tokenizer: a–z + apostrophe + space; blank id = 0.
ALPHABET = list("abcdefghijklmnopqrstuvwxyz") + ["'", " "]
BLANK = 0

def build_vocab():
    idx2sym = ["<blank>"] + ALPHABET
    sym2idx = {s: i + 1 for i, s in enumerate(ALPHABET)}
    sym2idx["<blank>"] = BLANK
    return idx2sym, sym2idx

@dataclass
class CharTokenizer:
    idx2sym: list
    sym2idx: dict
    blank_id: int = BLANK

    @classmethod
    def default(cls):
        i2s, s2i = build_vocab()
        return cls(i2s, s2i, BLANK)

    def text_to_ids(self, text: str):
        text = text.strip().lower()
        ids = []
        for ch in text:
            if ch in self.sym2idx:
                ids.append(self.sym2idx[ch])
            elif ch == "’":  # handle curly apostrophe
                ids.append(self.sym2idx["'"])
        return ids

    def ids_to_text(self, ids):
        out = []
        for i in ids:
            if i == self.blank_id:
                continue
            if 0 <= i < len(self.idx2sym):
                out.append(self.idx2sym[i])
        return "".join(out).replace("  ", " ").strip()