"""Record available Flickr attribution without changing the frozen VSR inputs."""

import argparse
import json
import re
import ssl
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

import certifi

TLS = ssl.create_default_context(cafile=certifi.where())


def lookup(row):
    source = row["flickr_source"]
    filename = Path(urlparse(source).path).name
    match = re.match(r"(\d+)_[0-9a-f]+(?:_[a-z0-9]+)?\.jpg$", filename)
    identity = {
        "image_id": row["image_id"],
        "image": row["image"],
        "source_jpeg": source,
        "coco_license": "CC BY 2.0",
        "license_url": "https://creativecommons.org/licenses/by/2.0/",
    }
    if match is None:
        return {**identity, "status": "missing_photo_id"}
    photo_id = match[1]
    source_page = f"https://www.flickr.com/photo.gne?id={photo_id}"
    identity["photo_url"] = source_page
    try:
        with urlopen(Request(source_page, method="HEAD"), context=TLS, timeout=15) as reply:
            photo_page = reply.geturl()
        photo_page_url = urlparse(photo_page)
        if photo_page_url.hostname != "www.flickr.com" or not photo_page_url.path.startswith("/photos/"):
            return {**identity, "status": "redirect_without_photo_page"}
        endpoint = "https://www.flickr.com/services/oembed/?" + urlencode({"url": photo_page, "format": "json"})
        with urlopen(endpoint, context=TLS, timeout=15) as reply:
            attribution = json.load(reply)
        return {
            **identity,
            "status": "available",
            "photo_url": photo_page,
            "title": attribution.get("title"),
            "author": attribution.get("author_name"),
            "author_url": attribution.get("author_url"),
            "flickr_current_license": attribution.get("license"),
        }
    except (URLError, TimeoutError, json.JSONDecodeError) as error:
        return {**identity, "status": "unavailable", "reason": type(error).__name__}
    finally:
        time.sleep(0.12)


def main(data: Path, output: Path):
    photos = {}
    for split in ("train", "dev", "test"):
        for line in (data / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            photos.setdefault(row["image_id"], row)
    counts = {"available": 0, "missing_photo_id": 0, "redirect_without_photo_page": 0, "unavailable": 0}
    with output.open("x", encoding="utf-8") as stream, ThreadPoolExecutor(max_workers=4) as pool:
        for credit in pool.map(lookup, (photos[key] for key in sorted(photos))):
            counts[credit["status"]] += 1
            stream.write(json.dumps(credit, ensure_ascii=False) + "\n")
    sys.stdout.write(json.dumps(counts) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.data, args.output)
