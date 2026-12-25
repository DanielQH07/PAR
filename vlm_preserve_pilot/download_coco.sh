#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 ]]; then
    printf 'Usage: bash %s /path/to/coco2017\n' "$0" >&2
    exit 2
fi
mkdir -p -- "$1"
cd -- "$1"
mkdir -p zips

coco_bucket=https://s3.amazonaws.com/images.cocodataset.org
download_archive() {
    local object=$1 expected=$2
    local archive="zips/${object##*/}"
    if [[ ! -f "$archive" ]]; then
        curl --fail --location --retry 4 --connect-timeout 30 \
            --continue-at - --output "$archive.part" "$coco_bucket/$object"
        printf '%s  %s\n' "$expected" "$archive.part" | sha256sum --check
        mv -- "$archive.part" "$archive"
    else
        printf '%s  %s\n' "$expected" "$archive" | sha256sum --check
    fi
}

download_archive zips/train2017.zip 69a8bb58ea5f8f99d24875f21416de2e9ded3178e903f1f7603e283b9e06d929
download_archive zips/val2017.zip 4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05
download_archive annotations/annotations_trainval2017.zip 113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268

unzip -q -n zips/train2017.zip
unzip -q -n zips/val2017.zip
unzip -q -n zips/annotations_trainval2017.zip 'annotations/instances_*2017.json'

python3 - <<'PY'
import json
from pathlib import Path

categories = None
for split, expected in (("train2017", 118287), ("val2017", 5000)):
    with Path(f"annotations/instances_{split}.json").open() as stream:
        data = json.load(stream)
    expected_images = {image["file_name"] for image in data["images"]}
    actual_images = {image.name for image in Path(split).glob("*.jpg") if image.stat().st_size}
    split_categories = {category["id"]: category["name"] for category in data["categories"]}
    if len(expected_images) != expected or actual_images != expected_images:
        raise SystemExit(f"{split}: image files do not match COCO annotations")
    if len(split_categories) != 80 or (categories is not None and categories != split_categories):
        raise SystemExit(f"{split}: category IDs do not match the 80-class COCO setup")
    categories = split_categories
    print(f"{split}: {expected} images, 80 classes")
print(f"COCO_ROOT={Path.cwd()}")
PY
