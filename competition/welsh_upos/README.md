# Welsh part-of-speech tagging with Nemotron 3 Nano 4B

The input gives the segmented words of one Welsh sentence in order. The task returns one
Universal Dependencies part-of-speech tag per word. The evaluator accepts either a complete tag sequence or sparse corrections to the lookup. It checks alignment, token
accuracy, sentence accuracy and accuracy on words absent from the selected training data.
Both model arms receive the training-only lookup's suggested tags. During SFT, each training sentence receives suggestions computed without that sentence. The same lookup supplies the deterministic comparison.

The source is the official Welsh CCG treebank at a pinned Git revision. The preparation
script uses the provided word segmentation and preserves the official test partition.
Johannes Heinecke and Francis M. Tyers documented the treebank. The annotations are licensed CC BY-SA 4.0. [Heinecke and Tyers, 2019](https://aclanthology.org/W19-6904/) · [Welsh CCG](https://github.com/UniversalDependencies/UD_Welsh-CCG/tree/219e8d4f2f562fc1fb85a9df4ea91b5ea75c7665)

## Reproduce

Build the data with Python 3.12. The training and evaluation run on one H100 with the public
Halo Hopper 1.3.0 image and the checkout mounted at `/workspace`. The runner uses a private
Modal Volume named `halo-sz-nemotron-newspaper` for the cached public base model and checkpoint.

```bash
python3.12 -m competition.welsh_upos.cases --output-dir /tmp/welsh-upos-data
export WELSH_UPOS_DATA=/tmp/welsh-upos-data
export PYTHONPATH="$PWD"
modal run --detach competition/welsh_upos/modal_run.py \
  --run-id welsh-dev --output /tmp/welsh-dev.json
modal run --detach competition/welsh_upos/modal_run.py \
  --run-id welsh-test --train-from welsh-dev --output /tmp/welsh-test.json
```

Inside the image, score a prepared split directly with the same evaluator.

```bash
python -m competition.welsh_upos.evaluate --data /tmp/welsh-upos/test.jsonl \
  --split test --batch-size 16 --seed 42 --output /tmp/welsh-score.json
```

Supply `--adapter /path/to/adapter` for the trained configuration. Add `--arc` for the fixed
ARC-Challenge diagnostic. The measured recipe uses complete tag sequences. The report separates strict scoring and a lookup fallback for malformed model responses. Use `--corrections` in the data builder for the sparse development variant. The three greedy repeats check repeatability over the same test
sentences. The score assumes that the words are already segmented.
