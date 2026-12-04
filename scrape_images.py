
"""
Augle AI - Multi-keyword licensed image collector
Source: Wikimedia Commons
Automation: Playwright
Target: 150 relevant high-resolution electronics / PCB images

Output:
data/scraped_images_150/
    pcb_001.jpg
    pcb_002.jpg
    ...
    manifest.json
"""

import argparse
import html
import json
import re
import time

from pathlib import Path
from urllib.parse import (
    quote,
    unquote,
    urlparse,
    parse_qs,
)

import requests
from playwright.sync_api import sync_playwright


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = BASE_DIR / "data" / "scraped_images_150"
MANIFEST_PATH = OUTPUT_DIR / "manifest.json"

API_URL = "https://commons.wikimedia.org/w/api.php"

MAX_IMAGES = 150
MIN_WIDTH = 1024
MIN_HEIGHT = 768
MAX_FILE_SIZE = 15 * 1024 * 1024

MAX_PAGES_PER_KEYWORD = 2

ALLOWED_MIMES = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}

# Search terms are intentionally related to the
# printed circuit board / electronics domain.

KEYWORDS = [
    "printed circuit board",
    "PCB assembly",
    "computer motherboard",
    "electronic circuit board",
    "industrial control board",
    "microcontroller board",
    "circuit board close up",
    "electronics PCB",
    "printed circuit assembly",
    "circuit board manufacturing",
    "embedded system board",
    "electronic development board",
    "computer mainboard",
    "electronic components on PCB",
    "industrial electronics board",
]


# --------------------------------------------------
# HTTP SESSION
# --------------------------------------------------

session = requests.Session()

session.headers.update({
    "User-Agent": (
        "AugleAIInternAssignment/1.0 "
        "(educational image collection project)"
    )
})


def clean_text(value):
    """Remove HTML markup from Wikimedia metadata."""

    if not value:
        return ""

    value = re.sub(r"<[^>]+>", " ", str(value))
    return html.unescape(value).strip()


# --------------------------------------------------
# LICENSE FILTER
# --------------------------------------------------

def is_reusable_license(extmetadata):
    """
    Accept public-domain, CC0, CC BY and CC BY-SA.
    Reject unknown, NC and ND licenses.
    """

    license_name = clean_text(
        extmetadata.get("LicenseShortName", {}).get("value", "")
    ).lower()

    license_url = clean_text(
        extmetadata.get("LicenseUrl", {}).get("value", "")
    ).lower()

    combined = license_name + " " + license_url

    if not combined.strip():
        return False

    if "noncommercial" in combined or "non-commercial" in combined:
        return False

    if "no derivatives" in combined or "no-derivatives" in combined:
        return False

    if re.search(r"\b(nc|nd)\b", license_name):
        return False

    allowed = [
        "public domain",
        "cc0",
        "cc by",
        "cc-by",
        "creativecommons.org/licenses/by/",
        "creativecommons.org/licenses/by-sa/",
        "creativecommons.org/publicdomain/",
    ]

    return any(item in combined for item in allowed)


# --------------------------------------------------
# PLAYWRIGHT BROWSER SCRAPING
# --------------------------------------------------

def extract_file_title(href):
    """Extract a Wikimedia File title from a result link."""

    parsed = urlparse(href)

    if "/wiki/File:" in parsed.path:
        raw = parsed.path.split("/wiki/File:", 1)[1]
        return "File:" + unquote(raw.replace("_", " "))

    query = parse_qs(parsed.query)

    title = query.get("title", [""])[0]

    if title.startswith("File:"):
        return unquote(title.replace("_", " "))

    return None


def scrape_with_playwright(browser, keyword):
    """
    Open Wikimedia MediaSearch and extract
    file-page links using Playwright.
    """

    page = browser.new_page()

    search_url = (
        "https://commons.wikimedia.org/w/index.php"
        f"?search={quote(keyword)}"
        "&title=Special:MediaSearch&type=image"
    )

    titles = set()

    try:
        print(f"\n[Playwright] Searching: {keyword}")

        page.goto(
            search_url,
            wait_until="domcontentloaded",
            timeout=45000,
        )

        page.wait_for_timeout(1500)

        # Scroll to load additional image results.
        for _ in range(4):
            page.mouse.wheel(0, 1400)
            page.wait_for_timeout(700)

        links = page.locator("a[href]").evaluate_all(
            """
            elements => elements.map(a => a.href)
            """
        )

        for href in links:
            if "/wiki/File:" in href or "title=File%3A" in href:
                title = extract_file_title(href)

                if title:
                    titles.add(title)

        print(
            f"[Playwright] Found {len(titles)} file-page links"
        )

    except Exception as error:
        print(f"[Playwright warning] {error}")

    finally:
        page.close()

    return titles


# --------------------------------------------------
# WIKIMEDIA API SEARCH
# --------------------------------------------------

def search_commons_api(keyword):
    """
    Supplement browser-discovered results using
    Wikimedia's structured search API.
    """

    titles = set()

    params = {
        "action": "query",
        "format": "json",
        "list": "search",
        "srnamespace": 6,
        "srsearch": keyword,
        "srlimit": 50,
    }

    for page_number in range(MAX_PAGES_PER_KEYWORD):

        try:
            response = session.get(
                API_URL,
                params=params,
                timeout=30,
            )

            response.raise_for_status()

            data = response.json()

            for result in data.get("query", {}).get("search", []):
                title = result.get("title")

                if title:
                    titles.add(title)

            continuation = data.get("continue")

            if not continuation:
                break

            params.update(continuation)

        except Exception as error:
            print(f"[API warning] {error}")
            break

        time.sleep(0.3)

    return titles


# --------------------------------------------------
# IMAGE METADATA
# --------------------------------------------------

def get_image_metadata(titles):
    """
    Retrieve original image URLs, dimensions,
    licensing and attribution metadata.
    """

    metadata = []

    titles = list(titles)

    for start in range(0, len(titles), 40):

        batch = titles[start:start + 40]

        params = {
            "action": "query",
            "format": "json",
            "titles": "|".join(batch),
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
            "iiurlwidth": 1600,
        }

        try:
            response = session.get(
                API_URL,
                params=params,
                timeout=40,
            )

            response.raise_for_status()

            pages = response.json().get(
                "query", {}
            ).get("pages", {})

            for item in pages.values():

                image_info = item.get("imageinfo", [])

                if not image_info:
                    continue

                info = image_info[0]

                extmetadata = info.get("extmetadata", {})

                width = info.get("width", 0)
                height = info.get("height", 0)
                mime = info.get("mime", "")

                if width < MIN_WIDTH or height < MIN_HEIGHT:
                    continue

                if mime not in ALLOWED_MIMES:
                    continue

                if not is_reusable_license(extmetadata):
                    continue

                metadata.append({
                    "title": item.get("title", ""),
                    "url": info.get("url", ""),
                    "thumburl": info.get("thumburl", ""),
                    "page_url": info.get("descriptionurl", ""),
                    "width": width,
                    "height": height,
                    "mime": mime,
                    "sha1": info.get("sha1", ""),
                    "license": clean_text(
                        extmetadata.get(
                            "LicenseShortName", {}
                        ).get("value", "")
                    ),
                    "license_url": clean_text(
                        extmetadata.get(
                            "LicenseUrl", {}
                        ).get("value", "")
                    ),
                    "artist": clean_text(
                        extmetadata.get(
                            "Artist", {}
                        ).get("value", "")
                    ),
                    "credit": clean_text(
                        extmetadata.get(
                            "Credit", {}
                        ).get("value", "")
                    ),
                })

        except Exception as error:
            print(f"[Metadata warning] {error}")

        time.sleep(0.3)

    return metadata


# --------------------------------------------------
# DOWNLOAD IMAGE
# --------------------------------------------------


def download_image(item, index):
    """Download images politely with retry and backoff."""

    extension = ALLOWED_MIMES[item["mime"]]
    filename = f"pcb_{index:03d}{extension}"

    destination = OUTPUT_DIR / filename
    temporary = OUTPUT_DIR / (filename + ".part")

    # Prefer resized Wikimedia thumbnails.
    image_url = item.get("thumburl") or item["url"]

    for attempt in range(5):

        try:
            time.sleep(2)

            response = session.get(
                image_url,
                stream=True,
                timeout=60
            )

            if response.status_code == 429:
                wait = 10 * (2 ** attempt)
                print(f"Rate limited. Waiting {wait}s...")
                time.sleep(wait)
                continue

            response.raise_for_status()

            content_type = response.headers.get(
                "Content-Type", ""
            ).split(";")[0].lower()

            if content_type not in ALLOWED_MIMES:
                raise ValueError("Invalid image format")

            total_size = 0

            with open(temporary, "wb") as file:

                for chunk in response.iter_content(8192):
                    if not chunk:
                        continue

                    total_size += len(chunk)

                    if total_size > MAX_FILE_SIZE:
                        raise ValueError("Image exceeds size limit")

                    file.write(chunk)

            if total_size < 10000:
                raise ValueError("Image too small")

            temporary.replace(destination)

            return {
                **item,
                "filename": filename,
                "file_size_bytes": total_size,
            }

        except Exception as error:

            temporary.unlink(missing_ok=True)

            print(
                f"Attempt {attempt + 1}/5 failed: {error}"
            )

            if attempt < 4:
                time.sleep(10 * (2 ** attempt))

    return None

# --------------------------------------------------
# MANIFEST
# --------------------------------------------------

def load_manifest():

    if not MANIFEST_PATH.exists():
        return []

    try:
        return json.loads(
            MANIFEST_PATH.read_text(encoding="utf-8")
        )

    except Exception:
        return []


def save_manifest(entries):

    MANIFEST_PATH.write_text(
        json.dumps(entries, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


# --------------------------------------------------
# MAIN COLLECTION PIPELINE
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-images",
        type=int,
        default=MAX_IMAGES,
    )

    args = parser.parse_args()

    target = args.max_images

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = load_manifest()

    seen_hashes = {
        item.get("sha1")
        for item in manifest
        if item.get("sha1")
    }

    existing_count = sum(
        1
        for item in manifest
        if (OUTPUT_DIR / item.get("filename", "")).is_file()
    )

    print("=" * 60)
    print("AUGLE AI - MULTI-KEYWORD IMAGE COLLECTION")
    print("=" * 60)

    print(f"Target images: {target}")
    print(f"Existing valid images: {existing_count}")

    if existing_count >= target:
        print("Target already achieved.")
        return

    all_candidates = set()
    title_keywords = {}

    # Start Playwright browser.
    with sync_playwright() as playwright:

        browser = playwright.chromium.launch(
            headless=True
        )

        try:

            for keyword in KEYWORDS:

                if existing_count >= target:
                    break

                browser_titles = scrape_with_playwright(
                    browser,
                    keyword,
                )

                api_titles = search_commons_api(
                    keyword
                )

                combined = browser_titles | api_titles

                print(
                    f"Keyword: {keyword} | "
                    f"Unique results: {len(combined)}"
                )

                for title in combined:

                    all_candidates.add(title)

                    title_keywords.setdefault(
                        title, keyword
                    )

        finally:
            browser.close()

    print("\nTotal candidate file pages:", len(all_candidates))

    # Fetch metadata and filter licenses/resolution.
    items = get_image_metadata(all_candidates)

    print("Valid licensed high-resolution candidates:", len(items))

    # Remove duplicates and download.
    for item in items:

        if existing_count >= target:
            break

        sha1 = item.get("sha1")

        if sha1 and sha1 in seen_hashes:
            continue

        item["search_keyword"] = title_keywords.get(
            item["title"], "electronics PCB"
        )

        result = download_image(
            item,
            existing_count + 1,
        )

        if result:

            manifest.append(result)

            if sha1:
                seen_hashes.add(sha1)

            existing_count += 1

            save_manifest(manifest)

            print(
                f"[{existing_count}/{target}] "
                f"Downloaded: {result['filename']} "
                f"({result['width']}x{result['height']}) "
                f"| {result['license']}"
            )

    save_manifest(manifest)

    print("\n" + "=" * 60)
    print("COLLECTION FINISHED")
    print("=" * 60)

    print(f"Images collected: {existing_count}/{target}")
    print(f"Output folder: {OUTPUT_DIR}")
    print(f"Attribution manifest: {MANIFEST_PATH}")

    if existing_count < target:

        print(
            "\nWARNING: The 150-image target was not reached."
        )

        print(
            "Run again with additional keywords or inspect "
            "the license/resolution filters."
        )

    else:

        print("\n150-image target achieved!")


if __name__ == "__main__":
    main()
