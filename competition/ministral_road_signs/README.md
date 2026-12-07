# German traffic sign recognition with Ministral 3

This experiment measures whether Halo attention LoRA helps Ministral 3 3B Instruct distinguish similar German traffic signs. Each question shows a cropped sign and four descriptions. The evaluation scores the next-token logits for the four option letters. The development comparison also scores the trained adapter with the image removed.

The data builder selects 30 training images and four development images per class from disjoint physical-sign tracks in the official GTSRB training archive. It resizes each entire crop to fit a 112-by-112 image with gray padding. The official test archives stay out of the development job. The builder records the original and prepared image digests and rejects shared decoded images across splits. [GTSRB source](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html)

In the Halo Hopper 1.3.0 image, put the official ZIP and outputs on a scratch volume and run these commands on one H200.

```bash
python -m competition.ministral_road_signs.cases pilot \
  --train-zip /data/GTSRB_Final_Training_Images.zip --output /data/roadsigns-pilot
python -m competition.ministral_road_signs.experiment pilot \
  --data /data/roadsigns-pilot --output /data/roadsigns-result
```

The development gate requires an eight-point accuracy gain over the base and a twenty-point lead over the image-free adapter. After a passing pilot, prepare the official test images and their separate ground-truth ZIP with the `cases test` command. Run `experiment test` with the prepared test directory and `--pilot` pointing to the original development output. It scores the same checkpoint on three paired seeds and runs a separate ARC-Challenge diagnostic.
