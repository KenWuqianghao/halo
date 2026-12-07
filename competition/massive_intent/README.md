# Voice intent routing with Ministral 3 8B

Classify a transcribed request into one of 16 intents and extract its literal slot values. The four supported scenarios are audio, lists, music, and playback. Labels follow the MASSIVE annotation taxonomy.

## Data

Prepare the en-US data from the official MASSIVE v1.1 archive. The generator verifies the archive hash and reconstructs each utterance from its original annotations. It keeps every official test case in the four scenarios and removes lower-priority utterances with an exact, delexicalized or lexical match across splits. The summary records the filtering rules, exceptions, and file digests. [Amazon MASSIVE Dataset, CC BY 4.0](https://huggingface.co/datasets/AmazonScience/massive/tree/ff6bd8e4b27c3543e4f8fe2108f32bb95a6f8740)

```bash
python -m competition.massive_intent.data --output-dir "$scratch/data"
```

## Training and evaluation

Run training and evaluation in the pinned Halo Hopper image on one H100. The recipe trains rank-8 LoRA on language-model attention. Both arms receive the same 16 intent definitions, slot catalog and two examples.

```bash
python -m competition.massive_intent.train --data "$scratch/data/train.jsonl" --output "$scratch/train"
python -m competition.massive_intent.evaluate --input "$scratch/data/test.jsonl" \
  --output "$scratch/reports" --suite --adapter "$adapter" --seeds 42,43,44 \
  --temperature 0.2 --batch-size 16 --max-new-tokens 192
```

Set `adapter` to the checkpoint selected on development data. Joint exact match requires both the correct intent and the exact multiset of slot name and value pairs. The evaluator accepts one JSON object, optionally in a single Markdown fence. It records raw JSON validity separately. Extra fields, duplicate keys, malformed JSON and truncated responses do not receive credit. [Pinned Ministral 3 8B model](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/tree/fb3313d27dd71163eb24636a1845883489b542f2)
