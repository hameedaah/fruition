# Fruition

**AI-powered fruit recognition and interactive nutritional information**

Fruition is a computer vision application that identifies fruits from photographs across 100 supported classes. It combines transfer learning, lightweight ONNX inference and a Google Gemini-powered conversational assistant to make fruit recognition interactive and accessible through a web browser.

Users can upload an image or capture one with their camera, review the top three predictions and ask follow-up questions about the selected fruit. A local reference database provides information and recipe suggestions when generative AI is unavailable.

**Deployment:** [Live application](https://fruition-nine.vercel.app/)

## Model performance

| Model | Validation top-1 | Held-out top-1 | Held-out top-3 | ONNX size |
|---|---:|---:|---:|---:|
| Archived CNN | 55.36% | 34.94% | 55.99% | 26.17 MB |
| MobileNetV3Small | 63.30% | Not evaluated | Not evaluated | 3.95 MB |
| **EfficientNetB0** | **72.04%** | **72.07%** | **87.78%** | **16.54 MB** |

EfficientNetB0 powers the deployed application. It was selected using validation loss, then evaluated on the held-out dataset. Compared with the archived CNN on the same held-out records, it improved top-1 accuracy by approximately **37.1 percentage points**.

The evaluation used an audited dataset comprising 29,212 training, 7,632 validation and 4,862 held-out images. Only the selected transfer-learning model was evaluated on the held-out split.

At the calibrated 65% confidence threshold, the classifier accepted 60.65% of evaluation images, with 89.79% accuracy among those accepted predictions. Predictions below this threshold are presented as tentative matches. Confidence is not the same as measured classification accuracy.

## Features

- Classify fruit images across 100 supported categories.
- Upload JPEG, PNG or WebP images, or capture a photograph using a device camera.
- View the top three predicted classes and calibrated confidence scores.
- Ask context-aware questions using Google Gemini.
- Access local fruit information and recipe suggestions without depending on the Gemini API.
- Run efficient CPU inference using an exported ONNX model.

## Application preview

<!-- Add actual application screenshots below after uploading them to docs/images/. -->

## Technology stack

| Technology | Purpose |
|---|---|
| Python and FastAPI | API and application logic |
| Jinja2, HTML, CSS and JavaScript | Web interface |
| EfficientNetB0 and MobileNetV3Small | Pretrained feature extractors for model comparison |
| ONNX Runtime | CPU inference |
| Pillow | Image decoding, orientation handling and resizing |
| Google Gemini | Context-aware generative AI conversations |
| Vercel | Application deployment |

## System architecture

```mermaid
flowchart TD
    A[Browser: camera or image upload] --> B[FastAPI application]
    B --> C[Pillow image preprocessing]
    C --> D[ONNX Runtime: EfficientNetB0]
    D --> E[Top-three predictions and calibrated confidence]
    E --> F[Jinja2 web interface]
    F --> G[Context-aware chat request]
    G --> H[Google Gemini]
    G --> I[Local fruit reference data]
    H --> F
    I --> F
```

The selected fruit label and chat message are sent to Google Gemini when generative chat is enabled. Uploaded photographs are processed by the FastAPI inference pipeline and are not sent to Gemini.

## Dataset and methodology

The project uses the Kaggle Fruit Classification Dataset, which contains labelled images across 100 fruit categories. The raw archive is excluded from version control.

### Data preparation

- Construct a stratified training and validation split with a fixed random seed of 42.
- Reserve the separate labelled validation CSV as the external evaluation partition.
- Screen perceptual duplicates using difference hashes, remove conflicting groups and retain representative images with evaluation partitions prioritised.
- Standardise RGB images to 160 × 160 pixels for the transfer-learning models.

Duplicate screening is a heuristic; it cannot guarantee that visually related photographs or different views of the same specimen are separated.

### Model development

The experiments compare an archived CNN baseline with MobileNetV3Small and EfficientNetB0. Pretrained ImageNet feature extractors are used with classification heads trained on the fruit dataset. Feature standardisation is fitted on training data, with dropout, AdamW, learning-rate reduction and early stopping based on validation loss.

The selected classifier is exported to ONNX and numerically checked against its training implementation.

### Evaluation and calibration

The evaluation workflow measures top-1, top-3 and top-5 accuracy, macro F1, per-class performance and calibration error. Temperature scaling is fitted on validation logits, and an acceptance threshold is selected using validation data.

The held-out results describe performance on the audited dataset. They do not establish accuracy on new phone photographs or previously unseen fruit categories. Prior use of the public evaluation split and the unknown training history of the archived CNN also limit the independence of baseline comparisons.

## Project structure

```text
fruition/
├── app.py                     # FastAPI application
├── model/                     # ONNX model files and metadata
├── src/                       # Inference and application modules
├── static/                    # Browser assets
├── templates/                 # Jinja2 templates
├── training/                  # Dataset audit, training and evaluation
├── notebooks/                 # Research notebooks
├── reports/                   # Model evaluation and supporting reports
├── tests/                     # Automated and browser tests
├── test_images/               # Sample images for inference testing
├── .github/workflows/         # CI workflows
├── .env.example               # Example environment configuration
├── .python-version
├── .vercelignore
├── requirements.txt           # Inference and application dependencies
├── requirements-training.txt  # Training dependencies
├── vercel.json
└── README.md
```

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/hameedaah/fruition.git
cd fruition
```

### 2. Create a Python 3.12 environment

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install runtime dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure Gemini

Copy `.env.example` to `.env` and supply the following values:

```dotenv
GOOGLE_API_KEY=your_google_api_key_here
GEMINI_MODEL=your_available_gemini_model
```

Use a Gemini model that is available to your account. Keep API credentials server-side and never commit them. Classification and local reference responses remain available without Gemini credentials or when the provider is unavailable.

### 5. Start the application

```bash
python -m uvicorn app:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) to use the application. 

Camera access requires browser permission and a secure context (localhost or HTTPS).

The default classifier is EfficientNetB0. To use another available model, set `FRUIT_MODEL` to its ONNX filename stem and restart the application. Each model requires its matching JSON metadata in `model/`.

## API endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Loads the selected model and reports architecture and supported class count |
| POST | `/predict` | Accepts an image as multipart field `file` and returns predictions, confidence and alternatives |
| POST | `/chat` | Accepts a message and the selected fruit label and returns a contextual response |

Image uploads are documented as limited to 4,000,000 bytes and 20 megapixels.

## Reproduce the experiments

Obtain the Kaggle Fruit Classification Dataset through its authorised source and place the archive at `data/fruit.zip`. Preserve its internal file structure. Only the labelled training and validation CSV files are used; the unlabelled test CSV cannot provide accuracy.

With the virtual environment activated:

```bash
python -m pip install -r requirements-training.txt

python -m training.audit
python -m training.evaluate baseline valid

python -m training.features mobile
python -m training.train mobile

python -m training.features efficient
python -m training.train efficient
```

After selecting the model using validation results, evaluate the selected candidate using its model stem:

```bash
python -m training.evaluate MODEL test
```

Replace `MODEL` with the selected model stem from the model metadata.

To recreate the archived baseline, place the original H5 checkpoint at `model/fruit_classifier_model.h5` and run:

```bash
python -m training.export_baseline
python -m training.verify_baseline
```

The export and training commands can replace generated model artefacts. Archive existing model pairs before retraining. Feature extraction requires access to pretrained ImageNet weights. Use a fresh feature cache when changing datasets or preprocessing.

Optional fine-tuning can be performed with:

```bash
python -m training.finetune efficient --epochs 10
```

Fine-tuned candidates use a separate `_tuned` suffix and should be selected using validation results.

## Testing

With the training dependencies installed, run the automated tests:

```bash
python -m unittest discover -s tests -v
```

For browser tests, start the application on port 8097:

```bash
python -m uvicorn app:app --port 8097
```

In a separate terminal, run the browser test script using Node 24 and Chrome:

```bash
node tests/browser.mjs
```

Set `CHROME` to the browser executable if required. Sample unlabelled photographs are used for inference and response-structure testing, not accuracy measurement.

## Deployment

Fruition is deployed on Vercel as a FastAPI application using Python 3.12 and ONNX Runtime. Runtime dependencies are separated from training dependencies, and deployment exclusions keep raw datasets, notebooks and archived training checkpoints outside the production bundle.

Configure `GOOGLE_API_KEY` and `GEMINI_MODEL` through the deployment environment rather than committing credentials. Monitor API usage and configure provider limits before making public generative chat available.

## Limitations and future work

- The classifier ranks known classes and cannot reliably reject unfamiliar objects.
- Lighting, backgrounds, camera quality and fruit appearance can affect predictions.
- Performance on the dataset is not equivalent to performance in real-world agricultural settings.
- Nutritional and recipe information is general educational content, not medically reviewed advice. Do not use the classifier to determine whether an unidentified fruit is safe to eat.

Future work includes independent field-image evaluation, unknown-class detection, expanded produce coverage and additional calibration testing.
