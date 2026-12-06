# Contract decisions with cited evidence

Qwen3 reviews a non-disclosure agreement and returns a decision and a set of numbered evidence spans for each of 17 statements. The decisions are entailment, contradiction and not mentioned. The scorer reports label macro F1, evidence micro F1 on statements annotated as entailed or contradicted, and the number of statements with both an exact label and an exact citation set.

ContractNLI contains 423 training, 61 development and 123 test documents. Preparation preserves every official test document. It removes lower-priority duplicates with equal normalized text or at least 100 shared five-word shingles and either Jaccard similarity of at least 0.65 or smaller-document containment of at least 0.85. After filtering, there are 410 training and 60 development documents. [ContractNLI, CC BY 4.0](https://stanfordnlp.github.io/contract-nli/) · [Koreeda and Manning, 2021](https://aclanthology.org/2021.findings-emnlp.164/)

## Train and score in the Halo image

Download the [official dataset archive](https://stanfordnlp.github.io/contract-nli/#download) and save it as `/tmp/contract-nli.zip`. The preparation command checks its SHA-256 and writes the split audit beside the JSONL files.

```bash
python -m competition.contract_evidence.prepare --archive /tmp/contract-nli.zip --output /tmp/contract-evidence
python scripts/training/sft.py competition/contract_evidence/train.yaml
python -m competition.contract_evidence.evaluate --data /tmp/contract-evidence/dev.jsonl \
  --seed 42 --output /tmp/contract-evidence/dev-base-42.json
```

Score the adapter with the same command and a new output path. Pass `--adapter` with the saved checkpoint directory or Hub ID. Use `--include-test` when preparing a fresh directory to score the frozen test split.

## Run the paired experiment on Modal

The development job scores both models on one H100. The test job reads the same adapter and runs only when development label macro F1 and evidence F1 each improve by at least three percentage points. It uses greedy decoding at seeds 42, 43, and 44 and includes the first 100 ARC-Challenge test questions at seed 42. The development job has a 30-minute timeout and the full test has a 100-minute timeout.

```bash
PYTHONPATH="$PWD" uvx --from modal modal run --detach competition/contract_evidence/modal_run.py \
  --run-id contract-experiment --phase dev --output /tmp/contract-dev.json
PYTHONPATH="$PWD" uvx --from modal modal run --detach competition/contract_evidence/modal_run.py \
  --run-id contract-experiment --phase test --output /tmp/contract-test.json
```

The model pin and LoRA settings are in [train.yaml](train.yaml). Both jobs save raw predictions in the private volume `halo-sz-qwen-contract-evidence`.
