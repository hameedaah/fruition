# Fruition model card

## Intended use

EfficientNetB0 ranks 100 fruit labels for a single photograph. Use the top three suggestions to narrow a search. The classifier does not check edibility, identify toxicity, determine ripeness, detect multiple objects or recognise all non-fruit inputs. The optional conversational service is separate from the classifier.

## How it was built

The ImageNet-pretrained torchvision EfficientNetB0 backbone was frozen. A linear head with 20% dropout was trained on standardised 1,280-dimensional features. A validation-loss scheduler reduced the AdamW learning rate from 0.003. Training stopped after 13 epochs. Training-only feature standardisation was folded into the exported head. These scores are from the frozen-backbone experiment. The optional image augmentation and backbone fine-tuning stage was smoke-tested separately.

Pillow applies EXIF orientation and resizes RGB images to 160 by 160 with bilinear interpolation. The graph expects channel-first float32 pixels in the range 0 to 1. ImageNet normalisation is internal. The app divides logits by the validation-fitted temperature of approximately 1.338 and then applies softmax. The ordered labels, acceptance threshold and checksums are in [efficient.json](../model/efficient.json).

## Results and limitations

On the [4,862 retained external examples](efficient-test.json) the classifier achieved 72.07% top-1 accuracy, 87.78% top-3 accuracy, 92.08% top-5 accuracy and 71.40% macro F1. Ten-bin expected calibration error was 1.45 percentage points. Predictions clearing the 65% threshold still made errors on around one in ten accepted images.

Recall was particularly low for Indian Strawberry (23.53%), Hog Plum (31.91%) and Otaheite Apple (35.29%). Inspect the [confusion matrix](efficient-test.csv) before collecting more examples. Class support is small, and the dataset lacks reliable physical specimen identifiers. Similar images may remain after duplicate screening. Validation calibration and test accuracy may change with background clutter, lighting or unfamiliar fruit varieties.

The [local CPU benchmark](benchmark.json) measured median warm prediction time of 9.3 ms on 22 samples after a first image. It excludes network requests, browser work, Python process startup and hosting cold starts. The 23 repository images have no verified labels.

## Reproducibility

See the [training commands](../README.md#reproduce-the-experiments), [validation history](efficient-history.json), [audit](audit.json) and [validation metrics](efficient-valid.json). Selecting a future model against the published external scores requires a fresh independent final dataset.
