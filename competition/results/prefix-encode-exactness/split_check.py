"""Exactness over the whole sample: for up to 3 random word boundaries per document (anywhere, not only past the
budget), ids(text) == ids(text[:c]) + ids(text[c:]). Plus adversarial texts around the boundary."""
import random, re, sys
import pyarrow.parquet as pq
from tokenizers import Tokenizer
B = re.compile(r"(?<=[A-Za-z0-9]) (?=[A-Za-z])")
texts = pq.read_table("fineweb100k.parquet", columns=["text"]).column("text").to_pylist()
adv = ["a b", "1 a", "I'm here's it'll", "x́ ý", "e ́x", "abc  def", "abc def̀", "é été",
       "<|endoftext|> a", "a <|endoftext|>", "1234567 abc", "ABC def'S", "a\r\n b c", "େ aା", "foo/ bar", "x" * 5000 + " y" * 3]
rng = random.Random(0)
for name in sys.argv[1:]:
    tok = Tokenizer.from_file(f"tok/{name}/tokenizer.json")
    pre, post, docs = [], [], []
    for d, t in enumerate(texts + adv):
        cuts = [m.start() for m in B.finditer(t)]
        for c in rng.sample(cuts, min(3, len(cuts))):
            pre.append(t[:c]); post.append(t[c:]); docs.append(d)
    enc = lambda xs: [e.ids for e in tok.encode_batch_fast(xs, add_special_tokens=False)]
    full = enc(texts + adv); a = enc(pre); b = enc(post)
    bad = [(docs[i]) for i in range(len(pre)) if a[i] + b[i] != full[docs[i]]]
    print(f"{name}: {len(pre):,} cuts over {len(texts)+len(adv):,} texts, mismatches {len(bad)} {bad[:5]}", flush=True)
