
"""Grounding DINO zero-shot annotation pipeline.
Exports detected objects as COCO bounding-box annotations.
"""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from transformers import (
    AutoProcessor,
    AutoModelForZeroShotObjectDetection
)

MODEL_ID = "IDEA-Research/grounding-dino-tiny"

IMAGE_DIR = Path("data/scraped_images_150")
OUTPUT_DIR = Path("data/grounding_dino")
VIS_DIR = OUTPUT_DIR / "visualizations"


def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Loading Grounding DINO:", MODEL_ID)
    print("Device:", device)

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        MODEL_ID
    ).to(device)

    model.eval()
    return processor, model, device


def detect_objects(image, prompt, processor, model, device,
                   box_threshold=0.30, text_threshold=0.25):

    # Grounding DINO expects lowercase text prompts.
    inputs = processor(
        images=image,
        text=prompt.lower(),
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    try:
        results = processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[(image.height, image.width)]
        )
    except TypeError:
        # Compatibility with newer Transformers API.
        results = processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[(image.height, image.width)]
        )

    return results[0]


def annotate_dataset(prompt, max_images=None):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)

    processor, model, device = load_model()

    image_paths = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in
        [".jpg", ".jpeg", ".png", ".webp"]
    )

    if max_images:
        image_paths = image_paths[:max_images]

    coco = {
        "info": {
            "description": "Grounding DINO zero-shot annotations",
            "version": "1.0"
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": []
    }

    category_map = {}
    annotation_id = 1

    for image_id, image_path in enumerate(image_paths, start=1):

        print(f"\nProcessing {image_id}/{len(image_paths)}: "
              f"{image_path.name}")

        try:
            image = Image.open(image_path).convert("RGB")
            width, height = image.size

            detections = detect_objects(
                image,
                prompt,
                processor,
                model,
                device
            )

            coco["images"].append({
                "id": image_id,
                "file_name": image_path.name,
                "width": width,
                "height": height
            })

            draw = ImageDraw.Draw(image.copy())
            visual = image.copy()
            draw = ImageDraw.Draw(visual)

            boxes = detections["boxes"].cpu().tolist()
            scores = detections["scores"].cpu().tolist()
            labels = detections["text_labels"]

            detected_count = 0

            for box, score, label in zip(boxes, scores, labels):

                x1, y1, x2, y2 = box

                x1 = max(0, min(width, x1))
                y1 = max(0, min(height, y1))
                x2 = max(0, min(width, x2))
                y2 = max(0, min(height, y2))

                box_width = x2 - x1
                box_height = y2 - y1

                if box_width <= 0 or box_height <= 0:
                    continue

                label = str(label).strip().lower()

                if label not in category_map:
                    category_id = len(category_map) + 1
                    category_map[label] = category_id

                    coco["categories"].append({
                        "id": category_id,
                        "name": label,
                        "supercategory": "object"
                    })

                coco["annotations"].append({
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": category_map[label],
                    "bbox": [
                        round(x1, 2),
                        round(y1, 2),
                        round(box_width, 2),
                        round(box_height, 2)
                    ],
                    "area": round(box_width * box_height, 2),
                    "iscrowd": 0,
                    "segmentation": [],
                    "score": round(float(score), 4)
                })

                draw.rectangle(
                    [x1, y1, x2, y2],
                    outline="red",
                    width=3
                )

                draw.text(
                    (x1, max(0, y1 - 15)),
                    f"{label} {score:.2f}",
                    fill="yellow"
                )

                annotation_id += 1
                detected_count += 1

            visual.save(VIS_DIR / image_path.name)

            print("Detections:", detected_count)

        except Exception as error:
            print("Error processing image:", error)

    output_file = OUTPUT_DIR / "annotations_grounding_dino.json"

    output_file.write_text(
        json.dumps(coco, indent=4)
    )

    print("\nAnnotation completed!")
    print("Images:", len(coco["images"]))
    print("Annotations:", len(coco["annotations"]))
    print("Categories:", coco["categories"])
    print("COCO JSON:", output_file)
    print("Visualizations:", VIS_DIR)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--prompt",
        default="printed circuit board.",
        help="Text prompts separated by periods."
    )

    parser.add_argument(
        "--max-images",
        type=int,
        default=None
    )

    args = parser.parse_args()

    annotate_dataset(
        prompt=args.prompt,
        max_images=args.max_images
    )
