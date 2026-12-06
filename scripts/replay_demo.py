from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from uuid import UUID

from aegis.sensors import FrameArtifactStore, FrameDecoder, ReplayClock, SyntheticFrameSource


def build_demo(output: Path) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    source = SyntheticFrameSource(width=320, height=240, fps=10, frame_count=12, seed=42)
    decoder = FrameDecoder()
    clock = ReplayClock(deterministic_no_wait=True)
    clock.start(0)
    store = FrameArtifactStore(output / "frames")
    mission = UUID("10000000-0000-0000-0000-000000000001")
    rows = []
    source.open()
    try:
        for _ in range(12):
            frame = source.read()
            if frame is None:
                raise RuntimeError("Synthetic source ended before all frames were replayed")
            decoded = decoder.decode(frame)
            timing = clock.tick(decoded.source_timestamp_ns)
            artifact = store.store(decoded, mission_id=mission, sensor_id="synthetic-rgb")
            content = store.read_verified(artifact.relative_path, artifact.reference.sha256)
            rows.append({
                "time_ms": timing.replay_timestamp_ns / 1_000_000,
                "digest": artifact.reference.sha256,
                "image": "data:image/png;base64," + base64.b64encode(content).decode("ascii"),
            })
    finally:
        source.close()

    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    target = output / "replay.html"
    target.write_text(template.replace("__FRAME_DATA__", json.dumps(rows)), encoding="utf-8")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a deterministic 12-frame replay.")
    parser.add_argument("--output", type=Path, default=Path("demo"))
    print(build_demo(parser.parse_args().output))

