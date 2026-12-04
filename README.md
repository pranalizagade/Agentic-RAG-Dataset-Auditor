# Augle AI Internship Assignment
## Automated Curation, Vision Training & LLM Data Auditing

An end-to-end AI/ML pipeline that automates industrial image collection, zero-shot object annotation, custom CNN training, experiment tracking, and LLM-powered dataset auditing using Retrieval-Augmented Generation (RAG).

## 1. Project Overview

This project implements an intelligent data pipeline for printed circuit board (PCB) imagery.

It combines browser automation, computer vision, deep learning, and agentic AI to transform raw images into annotated datasets, train a custom PyTorch model, and provide natural-language insights into dataset quality and training metrics.

### Key Features

- Automated image collection using Playwright.
- Multi-keyword PCB image search.
- Image attribution metadata collection.
- Zero-shot object detection using Grounding DINO.
- Automatic bounding-box annotation in COCO JSON format.
- OpenCV-based preprocessing and affine augmentation.
- Custom PyTorch Dataset and DataLoader.
- Custom CNN architecture and manual training loop.
- Learning-rate scheduling and early stopping.
- TensorBoard experiment tracking, including augmented sample images.
- ChromaDB-based vector storage.
- Groq-powered LLM auditor with custom Python tools.

## 2. System Architecture

```text
             IMAGE COLLECTION
                    |
          Playwright Automation
                    |
          Multi-keyword Search
                    |
             150 PCB Images
                    |
              Grounding DINO
                    |
             Object Detection
                    |
           Bounding Box Labels
                    |
                 COCO JSON
                    |
             Dataset Validation
                    |
           OpenCV Preprocessing
         Resize | Normalize | Augment
                    |
           Custom PyTorch Dataset
                    |
                Custom CNN
                    |
           Manual Training Loop
                    |
            TensorBoard Tracking
                    |
           Metrics and Checkpoints
                    |
              RAG DATA AUDITOR
                    |
       COCO JSON + Training Metrics
                    |
             Chunking and Embeddings
                    |
                 ChromaDB
                    |
                Groq LLM
                    |
             Python Tool Calling
                    |
          Natural Language Insights
```

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Browser Automation | Playwright |
| Object Detection | Grounding DINO |
| Image Processing | OpenCV |
| Dataset Format | COCO JSON |
| Deep Learning | PyTorch |
| Numerical Processing | NumPy |
| Experiment Tracking | TensorBoard |
| Vector Database | ChromaDB |
| LLM Provider | Groq |
| Version Control | Git and GitHub |

## 4. Project Structure

```text
augle_ai_assignment/
│
├── data/
│   ├── scraped_images_150/
│   └── grounding_dino/
│       ├── annotations_grounding_dino.json
│       └── visualizations/
│
├── checkpoints/
├── runs/
│   └── augle_demo/
├── chroma_db/
│
├── scrape_images.py
├── grounding_dino_annotate.py
├── collect_and_annotate.py
├── dataset.py
├── train.py
├── llm_auditor.py
│
├── metrics.json
├── model.pt
├── requirements.txt
├── README.md
└── .gitignore
```

## 5. Phase 1: Automated Collection and Annotation

### 5.1 Image Collection

Playwright is used to automate the collection of PCB-related images through multiple search keywords.

The scraper collects image files and maintains attribution metadata.

**Execution:**

```bash
python scrape_images.py --max-images 150
```

**Verified collection output:**

```text
COLLECTION FINISHED

Images collected: 150/150

Output folder: data/scraped_images_150

Attribution manifest:
data/scraped_images_150/manifest.json

150-image target achieved!
```

### 5.2 Zero-Shot Object Detection

Grounding DINO is used for zero-shot object detection. The annotation pipeline identifies relevant objects and generates bounding boxes.

The results are stored in COCO JSON format.

**Execution:**

```bash
python grounding_dino_annotate.py --max-images 150
```

**Verified output:**

```text
Annotation completed!

Images: 150
Annotations: 189

Categories:
1. circuit board
2. printed circuit board

COCO JSON:
data/grounding_dino/annotations_grounding_dino.json
```

### 5.3 COCO Dataset Validation

The generated annotations were checked for:

- Valid image-to-annotation references.
- Positive bounding-box dimensions.
- Valid annotation structure.
- Correct category references.

**Validation results:**

| Metric | Result |
|---|---:|
| Images | 150 |
| Annotations | 189 |
| Categories | 2 |
| Missing image IDs | 0 |
| Invalid bounding boxes | 0 |

All reported bounding boxes passed the implemented validation checks.

## 6. Phase 2: Custom PyTorch Training

### 6.1 Custom Dataset and Preprocessing

A custom PyTorch Dataset class is implemented in `dataset.py`.

The dataset parser reads COCO JSON annotations and retrieves corresponding images.

OpenCV preprocessing includes:

- Image resizing to 128 × 128.
- BGR-to-RGB conversion.
- Pixel normalization using ImageNet mean and standard deviation.
- Affine image transformations.
- Bounding-box coordinate transformation.
- Random rotation, scaling, and translation for augmentation.

The Dataset returns normalized image tensors and corresponding class labels.

### 6.2 Custom CNN Architecture

A custom convolutional neural network called `SmallCNN` is implemented using PyTorch without using pretrained architectures such as ResNet.

The architecture consists of three convolutional layers followed by a classification head.

**Architecture:**

| Layer | Configuration |
|---|---|
| Input | RGB image, 3 × 128 × 128 |
| Conv Block 1 | Conv2D (3 → 32), 3×3, BatchNorm, ReLU, MaxPool |
| Conv Block 2 | Conv2D (32 → 64), 3×3, BatchNorm, ReLU, MaxPool |
| Conv Block 3 | Conv2D (64 → 128), 3×3, BatchNorm, ReLU |
| Global Pooling | Adaptive Average Pooling (1×1) |
| Flatten | 128-dimensional feature vector |
| Regularization | Dropout (0.2) |
| Output | Fully connected layer (128 → 2) |

**Architectural Justification:**

- **Three convolutional layers:** Progressively extract visual features, from basic edges and textures to more complex patterns.
- **3×3 convolution kernels:** Capture local spatial information while maintaining computational efficiency.
- **Batch Normalization:** Stabilizes intermediate activations and supports consistent optimization.
- **ReLU activation:** Introduces non-linearity into the network.
- **Max Pooling:** Reduces feature-map dimensions and computational requirements.
- **Adaptive Average Pooling:** Converts feature maps into a fixed-size representation.
- **Dropout (0.2):** Provides regularization to help reduce overfitting.
- **Fully Connected Layer:** Maps the extracted 128-dimensional representation to two output categories.

The architecture is intentionally lightweight to support experimentation on a relatively small PCB image dataset and CPU-based environments.

### 6.3 Custom Training Loop

A manual PyTorch training loop is implemented without high-level Trainer wrappers.

The training process includes:

1. Forward propagation through the custom CNN.
2. Cross-entropy loss calculation.
3. Gradient computation using backpropagation.
4. Gradient reset using `optimizer.zero_grad()`.
5. Parameter updates using the Adam optimizer.

**Training Configuration:**

| Parameter | Configuration |
|---|---|
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Loss function | CrossEntropyLoss |
| Batch size | 4 |
| Training/validation split | 80% / 20% |
| Random seed | 42 |
| LR Scheduler | ReduceLROnPlateau |
| Scheduler patience | 2 epochs |
| Early stopping patience | 3 epochs |
| Maximum epochs | 8 |

The `ReduceLROnPlateau` scheduler adjusts the learning rate when validation loss stops improving.

Early stopping terminates training when validation loss fails to improve for the configured patience.

The best-performing model checkpoint is saved as:

- `model.pt`
- `checkpoints/best_model.pt`

Training history is exported to `metrics.json`.

### 6.4 Experiment Tracking with TensorBoard

TensorBoard is integrated through PyTorch's `SummaryWriter`.

The implementation records the following metrics at every epoch:

- Training loss.
- Validation loss.
- Validation accuracy.
- Learning rate.
- Augmented training sample images.

Experiment logs are stored in `runs/augle_demo`.

**Launch TensorBoard:**

```bash
tensorboard --logdir runs
```

Open the local TensorBoard URL displayed in the terminal to inspect training curves and logged images.

## 7. Phase 3: Agentic RAG Data Auditor

### 7.1 Overview

The LLM auditor provides a natural-language interface for understanding dataset statistics and training information.

It combines retrieval-augmented generation with custom Python tools.

### 7.2 RAG Pipeline

The workflow consists of:

1. Loading the COCO annotation JSON and training metrics.
2. Extracting relevant dataset information.
3. Splitting information into retrievable chunks.
4. Generating embeddings.
5. Storing embeddings in ChromaDB.
6. Retrieving relevant information based on user queries.
7. Passing retrieved context to the Groq-powered LLM.
8. Generating context-grounded responses.

### 7.3 Python Tool Calling

The auditor includes custom Python functionality for calculating dataset statistics and examining bounding boxes.

Supported capabilities include:

- Class distribution analysis.
- Class-imbalance identification.
- Bounding-box area calculation.
- Detection of suspiciously small bounding boxes.
- Dataset statistics retrieval.

### 7.4 Example Demo Queries

**Scenario 1: Class distribution**

```text
User:
Show class imbalance statistics.

Expected capability:
Retrieve category information and calculate
annotation counts and percentages.
```

**Scenario 2: Bounding-box analysis**

```text
User:
Find suspiciously small bounding boxes.

Expected capability:
Calculate bounding-box areas and identify
annotations below the configured threshold.
```

**Execution:**

```bash
python llm_auditor.py
```

The vector index should be built or refreshed using the latest COCO JSON and metrics before the final demonstration.

## 8. Installation and Setup

### Prerequisites

- Python 3.10 or a compatible project environment.
- Git.
- Groq API key.
- Internet connection for image collection and model setup.

### Step 1: Clone the Repository

```bash
git clone https://github.com/pranalizagade/augle-ai-intern-assignment.git

cd augle-ai-intern-assignment
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Never commit API keys or other secrets to GitHub.

### Step 5: Execute the Pipeline

```bash
python scrape_images.py --max-images 150

python grounding_dino_annotate.py --max-images 150

python train.py

python llm_auditor.py
```

The collection and annotation stages produce the dataset consumed by the training and auditing stages.

## 9. Verified Experimental Results

The following results were observed during implementation.

| Metric | Result |
|---|---:|
| Collected images | 150 |
| Generated annotations | 189 |
| Detected categories | 2 |
| Missing image references | 0 |
| Invalid bounding boxes | 0 |
| Dataset samples loaded | 189 |
| Input tensor dimensions | 3 × 128 × 128 |

### Dataset Loading Test

```text
Dataset loaded: 150 images
Valid annotations: 189

Total samples: 189

Tensor shape:
torch.Size([3, 128, 128])

Label:
tensor(0)
```

These are dataset and preprocessing validation results, not model accuracy or final training performance.

### Training Results

Training metrics are saved in `metrics.json`.

The actual training loss, validation loss, validation accuracy, and learning-rate history can be inspected from this file.

## 10. Reproducibility and Engineering Practices

- Modular Python scripts for separate pipeline stages.
- COCO-based annotation storage.
- Automated dataset validation.
- Random seed configuration for reproducibility.
- Environment variables for API credentials.
- Git-based version control.
- TensorBoard experiment monitoring.
- Image attribution metadata.

## 11. Future Improvements

- Improve annotation quality through manual review and filtering.
- Expand PCB-related image categories.
- Improve class balance and dataset diversity.
- Evaluate the CNN using a separate validation and test dataset.
- Improve RAG retrieval quality and refresh indexing automatically.
- Add more dataset-auditing tools and visual reports.

## 12. Repository

**GitHub:** https://github.com/pranalizagade/augle-ai-intern-assignment

**Repository visibility:** Private.

## Conclusion

This project demonstrates an integrated AI/ML workflow combining automated data collection, foundation-model-based object detection, custom deep learning, experiment tracking, and agentic RAG-based dataset auditing.

It explores how multiple AI components can work together to build an intelligent and reproducible data pipeline.
