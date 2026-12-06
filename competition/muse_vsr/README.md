# Spatial statement verification with Muse Glimmer 30B

The evaluator ranks `False` and `True` at Muse Glimmer's native answer boundary. For each statement it scores a prompt with the photo and the same prompt with no photo. Balanced accuracy averages recall over the two labels. The text-only control measures performance from the statement alone.

The preparation script joins VSR zero-shot annotations to the COCO 2017 photo metadata. It keeps CC BY 2.0 photos and gives test priority over development and training during overlap removal. The prepared records carry a source URL, license and photo hash. The attribution script can record current author metadata separately without changing training inputs. [VSR source](https://huggingface.co/datasets/cambridgeltl/vsr_zeroshot/tree/148b3777ceef4a1bfe46377614980836db7d12f2) · [COCO terms](https://cocodataset.org/dataset/termsofuse.htm)

Run from a Halo checkout in the public Blackwell image. Training uses one B200, the pinned Muse Glimmer image processor and the attention LoRA recipe. The recipe saves steps 35 and 70 for development selection.

```bash
python -m competition.muse_vsr.prepare \
  --sources "$scratch/sources" --destination "$scratch/vsr"
python -m competition.muse_vsr.train \
  --data "$scratch/vsr/train.jsonl" --images "$scratch/vsr/images" --output "$scratch/training"
python -m competition.muse_vsr.evaluate \
  --data "$scratch/vsr/dev.jsonl" --images "$scratch/vsr/images" \
  --adapter "$scratch/training/checkpoint/checkpoint-70" --output "$scratch/dev-70.json"
```

Use the test split after freezing the checkpoint. The optional `--arc` argument takes the fixed 64-question guard prepared by `prepare_arc.py` from the pinned ARC-Challenge test Parquet. [ARC source](https://huggingface.co/datasets/allenai/ai2_arc/blob/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge/test-00000-of-00001.parquet)
