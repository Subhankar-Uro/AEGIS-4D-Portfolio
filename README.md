# AEGIS-4D Portfolio

A local computer vision and synthetic replay demonstration built from the AEGIS-4D sensor pipeline. It shows how a generated frame becomes a decoded packet input, timestamped replay step and checksum-verified artifact.

![Offline replay with two local track labels and an annotated frame checksum](evidence/detector-replay-preview.png)

## Why build an inspectable perception loop?

A detector's boxes are useful only if a reviewer can understand their timing and replay the frame that produced them. I integrated CPU detection, a local tracker and existing verified frame storage into a small offline demonstration. Broader AEGIS research asks how an evidence-based world state can evolve over time. This release contains the standalone association and replay path.

[Perception and replay architecture, timing boundaries and roadmap](DESIGN.md) · [Model and input acquisition](DETECTOR_REPLAY.md) · [Validation results](VALIDATION.md)

## Run the synthetic replay

Use Python 3.11. From the source root, create an isolated virtual environment and install the reviewed pins.

~~~bash
python -m venv .venv
# Activate .venv for your shell.
python -m pip install --require-hashes --only-binary=:all: -r requirements.txt
python -m pytest -q
python -m scripts.replay_demo --output demo
~~~

Open `demo/replay.html` in a browser. Play, pause, step or scrub through 12 deterministic frames and inspect their replay times and checksums. The artifact store round-trips each encoded frame through a SHA-256 check before the viewer is generated. The demo runs offline with generated shapes after dependency installation.

~~~mermaid
flowchart TD
  A[Seeded synthetic source] --> B[Validated image decode]
  B --> C[Replay clock]
  C --> D[Atomic SHA-256 frame store]
  D --> E[Offline replay viewer]
~~~

The source subset retains the original clock, decoder, frame store and sensor contracts. The offline viewer is a small review surface for this subset. The private application has a separate API and dashboard.

## Run detection, local tracking and replay

The [standalone detector guide](DETECTOR_REPLAY.md) describes how to download two hash-verified assets from their original sources and run CPU YOLOX-S with an IoU tracker. Windows and Ubuntu each generated 24 checksum-verified frames. Twenty frames contained at least two simultaneous detections with assigned local labels. The viewer shows those outputs. Persistent identity quality remains unevaluated.

## Separate detector and tracking benchmark from the private pipeline

The earlier two-object crossing experiment used the same 48 FP32 frames for CPU and CUDA with the YOLOX-S ONNX Runtime adapter and ByteTrack. **Detector-only CUDA throughput was 36.33–37.43 FPS** on the RTX 5050 Laptop GPU across two orders. Synchronous detector-plus-tracker throughput was 34.07–37.46 FPS. The [CPU results](evidence/aegis-multitrack-cpu.json) and [CUDA results](evidence/aegis-multitrack-cuda.json) contain the individual measurements.

In a separate live-service CPU run, capture, processing and preview polling were near 30 FPS. Actual asynchronous detector inference was 1.72 FPS. There were 223 freshness drops and zero capture-level dropped frames. These are different measurements with distinct pipeline boundaries. The crossing experiment measured local track outputs, including predictions. Persistent identity quality and cross-camera accuracy remain unevaluated.

## Provenance

The replay pipeline and regression tests are adapted from original work by Soumya Subhankar Ranasingh on AEGIS-4D. The benchmark footage used the CC0 Chelsea photo by Stefan van der Walt with deterministic motion. Dependencies install separately; this snapshot includes neither model weights nor the private research application. [Chelsea license](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea) · [OpenCV Zoo YOLOX](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_yolox).

[Validation boundaries and detector replay chart](VALIDATION.md).

## Attribution and usage

Original materials by Soumya Subhankar Ranasingh are provided for portfolio inspection and technical discussion. Existing third-party terms apply to their respective materials. See the [copyright and usage notice](COPYRIGHT.md) for permissions and contact details.
