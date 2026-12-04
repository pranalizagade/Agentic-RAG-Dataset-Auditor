# Augle AI — AI Intern Assignment Prototype

## Scope and honesty
This is a runnable, time-boxed prototype of the requested three-phase pipeline.
The included 24-image circuit-board dataset is **synthetic**, created for reproducible testing.
It does not claim to have scraped 150 real images, run Grounding DINO/SAM, or trained on a production dataset.
The collector is provided as an optional Playwright starter. Real zero-shot annotation requires installing/configuring
Grounding DINO or SAM and reviewing generated labels.

## Architecture
1. `collect_and_annotate.py`: optional Playwright collection starter and COCO schema/reference validation.
2. `dataset.py`: COCO parser, OpenCV crop/resize/normalization, affine augmentation with transformed bounding-box corners.
3. `train.py`: custom CNN (no pretrained backbone), manual cross-entropy training loop, Adam, ReduceLROnPlateau,
   early stopping, and TensorBoard scalar logging.
4. `llm_auditor.py`: structured-data auditor with callable Python functions for class statistics and small boxes.
   Local routing makes the demo run without API credentials. For production, connect an LLM provider and vector store.

## Setup
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
If using Playwright:
```bash
playwright install chromium
```

## Run the demo
```bash
python collect_and_annotate.py
python train.py --epochs 8
python llm_auditor.py
```
Example auditor prompts:
- `Show class imbalance statistics`
- `Find suspiciously small bounding boxes`

TensorBoard:
```bash
tensorboard --logdir runs
```

## Design decisions
- Three convolutional stages (32/64/128 channels) increase feature capacity gradually.
- 3x3 kernels capture local edges and textures; pooling reduces spatial dimensions.
- Batch normalization stabilizes optimization; adaptive average pooling supports fixed-size output.
- Cross-entropy is appropriate for mutually exclusive object classes.
- Affine augmentation transforms all four bbox corners with the same 2D matrix, then clips the enclosing box to image bounds.

## Limitations / next steps
- Replace synthetic images and labels with 150+ legally collected high-resolution images.
- Integrate Grounding DINO for prompt-based detection and SAM for mask generation; export reviewed annotations to COCO.
- Add embedding-based retrieval (e.g. sentence-transformers + ChromaDB) and provider-backed LLM function calling.
- Add W&B/TensorBoard image grids and comprehensive COCO validation tests.
