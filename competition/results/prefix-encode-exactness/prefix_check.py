"""For each tokenizer: does encoding text[:c] (+ text[c:] when short) give the same first L ids as the full encode?"""

import sys
import time

import pyarrow.parquet as pq
from tokenizers import Tokenizer

L = 4096
texts = pq.read_table("fineweb100k.parquet", columns=["text"]).column("text").to_pylist()[:100000]


def cut_at(text, start):
    i = text.find(" ", start)
    while i != -1 and i + 1 < len(text):
        if text[i - 1].isascii() and text[i - 1].isalnum() and text[i + 1].isascii() and text[i + 1].isalpha():
            return i
        i = text.find(" ", i + 1)
    return None


for name in sys.argv[1:]:
    tok = Tokenizer.from_file(f"tok/{name}/tokenizer.json")
    long_idx = [k for k, t in enumerate(texts) if len(t) > 3 * L]
    t0 = time.time()
    full = [e.ids for e in tok.encode_batch_fast([texts[k] for k in long_idx], add_special_tokens=False)]
    tf = time.time() - t0
    total_full = sum(len(e.ids) for e in tok.encode_batch_fast(texts[:20000], add_special_tokens=False)) * 5
    for R in (4, 5, 6):
        cuts = [cut_at(texts[k], R * L) for k in long_idx]
        sel = [(k, c) for k, c in zip(long_idx, cuts, strict=False) if c is not None]
        t0 = time.time()
        pre = [e.ids for e in tok.encode_batch_fast([texts[k][:c] for k, c in sel], add_special_tokens=False)]
        short = [i for i, p in enumerate(pre) if len(p) < L]
        tails = [
            e.ids
            for e in tok.encode_batch_fast([texts[sel[i][0]][sel[i][1] :] for i in short], add_special_tokens=False)
        ]
        tp = time.time() - t0
        for i, t in zip(short, tails, strict=False):
            pre[i] = pre[i] + t
        fmap = dict(zip(long_idx, full, strict=False))
        bad = sum(
            1 for (k, c), p in zip(sel, pre, strict=False) if p[:L] != fmap[k][:L] or (len(p) < L and p != fmap[k])
        )
        saved = sum(len(fmap[k]) - len(p) for (k, c), p in zip(sel, pre, strict=False))
        sys.stdout.write(
            f"{name} R={R}: docs>{3 * L}ch {len(long_idx)}, cut {len(sel)}, short {len(short)}, MISMATCH {bad}, "
            f"tokens skipped {saved:,} of ~{total_full:,} ({100 * saved / total_full:.1f}%), "
            f"long-doc encode {tf:.1f}s -> {tp:.1f}s\n"
        )
        sys.stdout.flush()
