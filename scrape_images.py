
"""Playwright-based collection of freely licensed PCB images."""

import asyncio
import json
import re
from pathlib import Path
from urllib.parse import urlencode

from playwright.async_api import async_playwright

OUTPUT_DIR = Path("data/scraped_images")
METADATA_FILE = Path("data/scraped_image_metadata.json")

TARGET_IMAGES = 150
CATEGORY = "Category:Printed_circuit_boards"
API_URL = "https://commons.wikimedia.org/w/api.php"


def clean_filename(name):
    name = re.sub(r'[<>:"/\\|?*]', "_", name)
    return name[:150]


def permitted_license(metadata):
    license_name = metadata.get(
        "LicenseShortName", {}
    ).get("value", "").lower()

    return (
        license_name.startswith("cc by")
        or license_name.startswith("cc0")
        or "public domain" in license_name
    )


async def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    Path("data").mkdir(exist_ok=True)

    collected = []
    seen = set()

    async with async_playwright() as p:

        browser = await p.chromium.launch(headless=True)

        context = await browser.new_context(
            user_agent=(
                "AugleAIResearchProject/1.0 "
                "(educational dataset collection)"
            )
        )

        page = await context.new_page()

        continuation = {}

        while len(collected) < TARGET_IMAGES:

            params = {
                "action": "query",
                "generator": "categorymembers",
                "gcmtitle": CATEGORY,
                "gcmtype": "file",
                "gcmlimit": "50",
                "prop": "imageinfo",
                "iiprop": "url|size|extmetadata",
                "format": "json",
                **continuation
            }

            url = API_URL + "?" + urlencode(params)

            response = await page.goto(
                url,
                wait_until="domcontentloaded",
                timeout=60000
            )

            if not response or not response.ok:
                print("Wikimedia API request failed.")
                break

            data = json.loads(
                await page.locator("body").inner_text()
            )

            pages = data.get("query", {}).get("pages", {})

            if not pages:
                print("No more images found.")
                break

            for item in pages.values():

                if len(collected) >= TARGET_IMAGES:
                    break

                title = item.get("title", "")

                if title in seen:
                    continue

                info_list = item.get("imageinfo", [])

                if not info_list:
                    continue

                info = info_list[0]
                width = info.get("width", 0)
                height = info.get("height", 0)
                image_url = info.get("url", "")

                metadata = info.get("extmetadata", {})

                if not permitted_license(metadata):
                    continue

                if width < 800 or height < 600:
                    continue

                extension = Path(
                    image_url.split("?")[0]
                ).suffix.lower()

                if extension not in [".jpg", ".jpeg", ".png"]:
                    continue

                filename = (
                    clean_filename(title.replace("File:", ""))
                )

                if not filename.lower().endswith(extension):
                    filename += extension

                destination = OUTPUT_DIR / filename

                if destination.exists():
                    continue

                try:
                    download = await context.request.get(
                        image_url,
                        timeout=60000
                    )

                    if not download.ok:
                        continue

                    content = await download.body()

                    # Ignore unexpectedly small files.
                    if len(content) < 10000:
                        continue

                    destination.write_bytes(content)

                    record = {
                        "filename": filename,
                        "source": "Wikimedia Commons",
                        "source_title": title,
                        "source_url": info.get("descriptionurl"),
                        "image_url": image_url,
                        "width": width,
                        "height": height,
                        "license": metadata.get(
                            "LicenseShortName", {}
                        ).get("value", ""),
                        "license_url": metadata.get(
                            "LicenseUrl", {}
                        ).get("value", ""),
                        "artist": metadata.get(
                            "Artist", {}
                        ).get("value", "")
                    }

                    collected.append(record)
                    seen.add(title)

                    print(
                        f"[{len(collected)}/{TARGET_IMAGES}] "
                        f"Downloaded: {filename}"
                    )

                    await page.wait_for_timeout(300)

                except Exception as error:
                    print("Download error:", error)

            continuation = data.get("continue", {})

            if not continuation:
                print("Reached end of category.")
                break

        await browser.close()

    METADATA_FILE.write_text(
        json.dumps(collected, indent=4),
        encoding="utf-8"
    )

    print("\nCollection finished.")
    print("Images collected:", len(collected))
    print("Image folder:", OUTPUT_DIR)
    print("Attribution metadata:", METADATA_FILE)

    if len(collected) < TARGET_IMAGES:
        print(
            f"WARNING: Only {len(collected)} of "
            f"{TARGET_IMAGES} requested images were collected."
        )


if __name__ == "__main__":
    asyncio.run(main())
