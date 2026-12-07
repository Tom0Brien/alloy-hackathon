"""Download real-world test videos into runs/videos/ (not committed: check each source's license).

kitchen.mp4  25 frames of a 360-degree walkaround of a dining table with a LEGO bulldozer and placemats
             (the Mip-NeRF 360 "kitchen" scene), as packaged in the VGGT repository's examples.
room.mp4     8 frames sweeping a bedroom with a desk (VGGT repository examples).

    python scripts/fetch_test_videos.py
    realsim all runs/videos/kitchen.mp4 --run runs/kitchen --backend colmap --scale 0.163 --table-height 0.75

The kitchen scene never shows the floor, so scale comes from a reference: 0.163 m per COLMAP unit was
measured from the orange placemat, assuming a standard 45 x 30 cm mat. COLMAP's unit is arbitrary per
run, so re-measure if you re-run (see README, "Real test videos").
"""

import urllib.request
from pathlib import Path

BASE = "https://github.com/facebookresearch/vggt/raw/main/examples/videos/"
VIDEOS = {"kitchen.mp4": BASE + "kitchen.mp4", "room.mp4": BASE + "room.mp4"}

if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "runs" / "videos"
    out.mkdir(parents=True, exist_ok=True)
    for name, url in VIDEOS.items():
        path = out / name
        if not path.exists():
            print("downloading", url)
            urllib.request.urlretrieve(url, path)
        print(path, path.stat().st_size, "bytes")
