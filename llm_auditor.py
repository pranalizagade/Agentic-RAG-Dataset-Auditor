
import json
import os
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

MODEL = "openai/gpt-oss-120b"
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Local embedding model and persistent vector database
embedder = SentenceTransformer("all-MiniLM-L6-v2")
db = chromadb.PersistentClient(path="./chroma_db")
collection = db.get_or_create_collection(
    name="augle_dataset",
    metadata={"hnsw:space": "cosine"}
)


def load_coco():
    return json.loads(Path("data/grounding_dino/annotations_grounding_dino.json").read_text())


def dataset_statistics(coco):
    categories = {
        c["id"]: c["name"] for c in coco["categories"]
    }
    counts = {}
    for ann in coco["annotations"]:
        name = categories[ann["category_id"]]
        counts[name] = counts.get(name, 0) + 1

    return {
        "images": len(coco["images"]),
        "annotations": len(coco["annotations"]),
        "class_counts": counts
    }


def find_small_boxes(coco, min_area=1000):
    flagged = []

    for ann in coco["annotations"]:
        width = ann["bbox"][2]
        height = ann["bbox"][3]
        area = width * height

        if area < min_area:
            flagged.append({
                "annotation_id": ann["id"],
                "area": area,
                "bbox": ann["bbox"],
                "category_id": ann["category_id"]
            })

    return flagged


# Convert COCO and training metrics into searchable chunks
def create_chunks(coco):
    chunks = []

    categories = {
        c["id"]: c["name"] for c in coco["categories"]
    }

    chunks.append(
        "Dataset summary: " +
        json.dumps(dataset_statistics(coco))
    )

    for ann in coco["annotations"]:
        image = next(
            (im for im in coco["images"]
             if im["id"] == ann["image_id"]), {}
        )

        chunks.append(
            f"Annotation ID: {ann['id']}. "
            f"Image: {image.get('file_name')}. "
            f"Category: {categories.get(ann['category_id'])}. "
            f"Bounding box: {ann['bbox']}. "
            f"Area: {ann['area']}."
        )

    metrics_path = Path("metrics.json")
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        chunks.append(
            "Training metrics: " + json.dumps(metrics)
        )

    return chunks


def build_vector_store():
    chunks = create_chunks(load_coco())

    # Rebuild index to reflect latest dataset and metrics
    existing = collection.get()
    if existing["ids"]:
        collection.delete(ids=existing["ids"])

    embeddings = embedder.encode(
        chunks, normalize_embeddings=True
    ).tolist()

    collection.add(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=embeddings
    )

    print(f"Indexed {len(chunks)} document chunks in ChromaDB.")


# Semantic retrieval
def retrieve_context(question, top_k=4):
    query_embedding = embedder.encode(
        [question], normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, collection.count())
    )

    return results["documents"][0] if results["documents"] else []


# Actual Groq function-calling definitions
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "dataset_statistics",
            "description": "Calculate dataset image counts, annotation counts and class distribution.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "find_small_boxes",
            "description": "Find suspiciously small bounding boxes using their area.",
            "parameters": {
                "type": "object",
                "properties": {
                    "min_area": {
                        "type": "number",
                        "description": "Minimum bounding box area in pixels squared."
                    }
                },
                "required": ["min_area"]
            }
        }
    }
]


def execute_tool(name, arguments):
    coco = load_coco()

    if name == "dataset_statistics":
        return dataset_statistics(coco)

    if name == "find_small_boxes":
        return find_small_boxes(
            coco,
            float(arguments.get("min_area", 1000))
        )

    return {"error": "Unknown tool"}


def ask_auditor(question):
    context = retrieve_context(question)

    messages = [
        {
            "role": "system",
            "content": (
                "You are an AI dataset auditing assistant. "
                "Use retrieved context to ground your answers. "
                "Call Python tools when numerical dataset "
                "statistics or bounding-box analysis is needed. "
                "Never invent dataset values."
            )
        },
        {
            "role": "user",
            "content": (
                f"Question: {question}\n\n"
                f"Retrieved dataset context:\n"
                + "\n".join(context)
            )
        }
    ]

    # Agentic tool-calling loop
    for _ in range(4):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto"
        )

        msg = response.choices[0].message

        if not msg.tool_calls:
            return msg.content

        messages.append(
            msg.model_dump(exclude_none=True)
        )

        for call in msg.tool_calls:
            name = call.function.name
            args = json.loads(call.function.arguments)

            print(f"\n[Python tool executed: {name}]")

            result = execute_tool(name, args)

            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(result)
            })

    return "Maximum tool-call iterations reached."


if __name__ == "__main__":
    if not os.getenv("GROQ_API_KEY"):
        raise ValueError("GROQ_API_KEY missing. Check your .env file.")

    build_vector_store()

    print("\nAugle AI – Agentic RAG Dataset Auditor")
    print("Ask about your dataset. Type 'quit' to exit.\n")

    while True:
        question = input("You: ").strip()

        if question.lower() in ["quit", "exit"]:
            break

        try:
            print("\nAuditor:", ask_auditor(question), "\n")
        except Exception as error:
            print("Error:", error)
