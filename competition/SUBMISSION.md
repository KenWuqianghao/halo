# Document relation extraction with GPT-OSS 20B

The `ft-gpt-oss` candidate uses Halo attention LoRA on `openai/gpt-oss-20b`. It takes a document with annotated entity mentions and returns all directed triples in a fixed 16-relation catalog. The catalog and the checkpoint were selected using training and development data respectively. The test preserves all official Re-DocRED documents.

Across three matched test passes, exact triple micro F1 rose from 0.10066595888427758 to 0.6964848352009644 and cross-sentence recall rose from 0.017167598046619343 to 0.6841363338871268. The adapter returned valid output in 1,493 of 1,500 trials. It produced 17 exact complete graphs, so most test documents still had at least one missing or extra edge.

The [recipe and reproduction commands](redocred/README.md) use the public Halo Hopper image. The [run evidence](results/sz-redocred/RESULTS.md) records the dataset revision, all per-seed results, and the clean-checkout smoke. The branch of the public fork is `submit/ft-gpt-oss-redocred`. The public artifact links are pending.

Team lead: @KenWuqianghao

## Platforms used

Modal ran Halo SFT on one H100 and placed each paired test seed on its own H100 on a single node. A Modal Volume held the pinned model cache, checkpoint, and reports.

## What it builds on

- tonytan48/Re-DocRED (GitHub) at commit ccfb54f5ddf5836027c87badda10f6dfc56efaac: train, dev and test documents
- thunlp/docred at revision 7985b4e0371e6c61a756feb41b7b27becf71c666: data/rel_info.json.gz, the relation names
- allenai/ai2_arc ARC-Challenge at revision 210d026faf9955653af8916fad021475a3f00453: a general diagnostic

## Acknowledgment

- Rules read and accepted by @KenWuqianghao, 2026-12-02
- Rules read and accepted by @Sam120204, 2026-12-05
