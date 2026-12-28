# 🍓 Fruition

Fruition identifies one fruit in a photograph from 100 supported classes. Upload a JPEG, PNG or WebP, or take a photo with the camera. The interface shows three matches and lets you ask about the selected fruit. The confidence score describes a prediction. Dataset accuracy is measured separately.

This is an experimental classifier. It always ranks known classes, even for unfamiliar objects. Never use a match to decide if something is edible. The bundled nutrition text and recipe ideas are general information and have not been medically reviewed.

## Model results

The app defaults to EfficientNetB0. The selected checkpoint minimised validation loss. All new results use the [audited dataset](reports/audit.json) with 29,212 training, 7,632 validation and 4,862 held-out images.

| Model | Validation top-1 | Held-out top-1 | Held-out top-3 | ONNX size |
| --- | ---: | ---: | ---: | ---: |
| [Archived CNN](reports/baseline-test.json) | 55.36% | 34.94% | 55.99% | 26.17 MB |
| [MobileNetV3Small](reports/mobile-valid.json) | 63.30% | Unmeasured | Unmeasured | 3.95 MB |
| [EfficientNetB0](reports/efficient-test.json) | 72.04% | **72.07%** | **87.78%** | 16.54 MB |

The selected classifier improved top-1 accuracy by 37.12 percentage points over the archived model on these same held-out records. Only the winning transfer model was evaluated on the external split. The original project's reuse of this public split limits its independence. These scores do not measure performance on new phone photos.

The 65% confidence threshold accepted 60.65% of evaluation images. Among these, 89.79% were correct. Lower scores show a tentative guess. See the [model card](reports/MODEL_CARD.md) for limitations and [local timing](reports/benchmark.json) for CPU measurements.

## Run locally

Use Python 3.12 for the intended hosting environment. From the repository root in PowerShell run

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m uvicorn app:app --reload
```

Open [Fruition](http://127.0.0.1:8000) or the [interactive API documentation](http://127.0.0.1:8000/docs). Camera access requires localhost or HTTPS and browser permission.

FastAPI serves the Jinja2 template and static browser assets. Pillow handles orientation, RGB conversion and bilinear resizing. ONNX Runtime performs CPU inference. A model consists of a matching ONNX file and JSON metadata under `model/`. Set `FRUIT_MODEL` to the file stem to override the default and restart. The baseline ONNX export is included for comparison. The original H5 checkpoint stays local.

No API key is needed for classification. Local chat recognises requests for similar fruits and smoothie recipes and otherwise returns reference information. To enable generative chat, copy `.env.example` to `.env` and set both `GOOGLE_API_KEY` and `GEMINI_MODEL` to an available model on your account. Keep credentials server-side. Questions and the selected label go to Google when enabled. Photos are sent to FastAPI for inference and are not sent to Gemini by this app. If the provider fails, local responses remain available.

## API

| Route | Behaviour |
| --- | --- |
| GET /health | Loads the model and reports its architecture and class count |
| POST /predict | Multipart field `file`, up to 4,000,000 bytes and 20 megapixels. Returns `name` or `guess`, `confidence` in percent and three `alternatives`. The legacy `accuracy` key mirrors confidence. |
| POST /chat | JSON with `message` and the last returned `fruit` label. Missing context prompts a new identification. |

## Reproduce the experiments

Download the [Kaggle Fruit Classification Dataset](https://www.kaggle.com/datasets/icebearogo/fruit-classification-dataset) as `data/fruit.zip`. Keep the original archive structure. Only the labelled train and validation CSVs are used. The dataset's unlabelled test CSV cannot provide accuracy. Keep the local archive and intermediate feature files out of version control.

```powershell
.venv/Scripts/python -m pip install -r requirements-training.txt
.venv/Scripts/python -m training.audit
.venv/Scripts/python -m training.evaluate baseline valid
.venv/Scripts/python -m training.features mobile
.venv/Scripts/python -m training.train mobile
.venv/Scripts/python -m training.features efficient
.venv/Scripts/python -m training.train efficient
```

To rebuild the baseline, place the archived H5 at `model/fruit_classifier_model.h5`, run `python -m training.export_baseline` followed by `python -m training.verify_baseline`, then repeat baseline validation. The export and train commands replace their respective generated model pairs. Archive existing pairs before running new experiments. Use a fresh cache directory when switching datasets or preprocessing. Feature extraction downloads ImageNet weights once. Both backbones use 160×160 RGB input, scaled to 0–1 with ImageNet standardisation inside the graph. The frozen features are independent of labels. Fitting uses training-only feature standardisation, dropout, AdamW, learning rate reduction and early stopping on validation loss. The selected head is folded into the ONNX graph and checked against the training implementation.

The audit starts with a stratified 80/20 split of 40,000 records using seed 42. The external 5,000 labelled records in val.csv remain reserved for final evaluation. The audit removes conflicting difference-hash groups and keeps one representative per remaining group, favouring evaluation over validation over training. Matching hashes are a screening heuristic. They can merge unrelated images and miss different views of the same fruit. Specimen identity is unavailable. See [audit counts](reports/audit.json).

After comparing validation results run `python -m training.evaluate MODEL test` with the selected model stem. Reports contain top-1, top-3, top-5, macro F1, ten-bin calibration error and per-class metrics. Matrix rows are actual classes, columns are predictions, both in classnames.txt order. Temperature is fitted on validation logits. The acceptance threshold is the first 0.01 increment from 0.50 with at least 100 validation matches and 90% precision among accepted examples, or 1.0 if none qualifies. This does not detect unknown objects. The external test split is needed to assess calibration independently.

For an optional second stage run `python -m training.finetune mobile --epochs 10` or replace mobile with efficient. It writes a separate candidate with a `_tuned` suffix. Only training images receive horizontal flips, rotation, translation, zoom and mild colour variation. The last two feature blocks and head train at 1e-5 with frozen batch normalisation statistics. This stage is compute-intensive. Select candidates by validation before obtaining independent evaluation data.

## Historical results

The [original Keras notebook](notebooks/cnn-fruit-classifier.ipynb) recorded 35.71% peak validation accuracy, 34.61% at minimum validation loss, and 34.58% on the original external 5,000 images. Its 16/32/64-filter CNN differs from the archived H5 with 32/64/128 filters and a 256-unit dense layer. The H5 training history is unknown, so overlap with evaluation data cannot be ruled out. The notebook is historical and uses Kaggle paths plus TensorFlow, pandas, matplotlib and seaborn in a separate environment.

## Tests

With training dependencies installed run `python -m unittest discover -s tests -v`. For browser testing serve the app on port 8097 and run `node tests/browser.mjs` with Node 24 and Chrome. Set CHROME to the browser executable if necessary. The 23 unlabelled sample photos cover inference and response structure only.

## Hosting

Vercel should build the root FastAPI project with Python 3.12 and runtime requirements only. The CLI exclusion file omits datasets, notebooks, training dependencies and the archived H5. Verify the generated bundle size, cold start, /health, a camera upload and chat on a preview before promoting to production. Keep provider credentials in the hosting environment. Use provider quotas and request limits before enabling paid public chat. No live URL is implied by this configuration.
