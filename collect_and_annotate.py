"""Optional Playwright image collector and annotation starter.
For a real dataset, respect each website's robots.txt and terms.
The bundled demo uses synthetic images and COCO annotations.
"""
import argparse, json, os, re, urllib.parse
from pathlib import Path
from playwright.sync_api import sync_playwright
import requests

def collect_images(query: str, output_dir="data/images", limit=150):
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    url = "https://www.google.com/search?tbm=isch&q=" + urllib.parse.quote(query)
    saved = 0
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1400, "height": 900})
        page.goto(url, wait_until="domcontentloaded", timeout=60000)
        for _ in range(8):
            page.mouse.wheel(0, 2500)
            page.wait_for_timeout(700)
        candidates = page.locator("img").evaluate_all(
            "(els) => els.map(e => e.currentSrc || e.src).filter(u => u && u.startsWith('http'))"
        )
        for idx, src in enumerate(dict.fromkeys(candidates)):
            if saved >= limit: break
            try:
                if "gstatic" in src and "data:image" in src: continue
                response = requests.get(src, timeout=10, headers={"User-Agent":"Mozilla/5.0"})
                if response.ok and response.headers.get("content-type","").startswith("image/"):
                    path = out / f"scraped_{saved:04d}.jpg"
                    from PIL import Image
                    import io
                    Image.open(io.BytesIO(response.content)).convert("RGB").save(path, quality=92)
                    saved += 1
            except Exception:
                pass
        browser.close()
    return saved

def validate_coco(path):
    data=json.loads(Path(path).read_text())
    image_ids={x["id"] for x in data["images"]}
    category_ids={x["id"] for x in data["categories"]}
    assert all(a["image_id"] in image_ids for a in data["annotations"])
    assert all(a["category_id"] in category_ids for a in data["annotations"])
    for a in data["annotations"]:
        x,y,w,h=a["bbox"]
        assert w >= 0 and h >= 0
    return True

if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--query", default="industrial circuit board")
    ap.add_argument("--limit", type=int, default=150)
    ap.add_argument("--scrape", action="store_true")
    ap.add_argument("--coco", default="data/annotations.json")
    args=ap.parse_args()
    if args.scrape:
        print("Downloaded:", collect_images(args.query, limit=args.limit))
    print("COCO valid:", validate_coco(args.coco))
    print("NOTE: connect Grounding DINO/SAM for real zero-shot annotations; bundled labels are synthetic.")
