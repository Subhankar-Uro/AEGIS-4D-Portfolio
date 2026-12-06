# Reproduce detection, local tracking and replay

The standalone demo runs the OpenCV Zoo YOLOX-S model on the CPU. It composites two transformed copies of a licensed photo into a 24-frame crossing scene with a short occlusion. A one-to-one intersection-over-union tracker labels visible detections, then the existing AEGIS-4D replay clock and frame store verify every annotated frame. The output includes an offline browser viewer, individual artifacts and frame-level detection and tracking records.

~~~mermaid
flowchart LR
  A[CC0 photo and generated motion] --> B[OpenCV DNN YOLOX-S]
  B --> C[Session-local box association]
  C --> D[Annotated frames and per-frame detections]
  D --> E[AEGIS replay clock and verified frame store]
  E --> F[Offline viewer]
~~~

## Acquire the inputs

Install the pinned Python 3.11 dependencies using the [README](README.md). Save the following downloads in a local `inputs` directory. The script verifies each file's SHA-256 before loading it. The archive includes the acquisition instructions and measured records. The weight and photo files are downloaded separately.

| File | Provenance | SHA-256 |
| --- | --- | --- |
| [Save as `yolox.onnx`](https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/object_detection_yolox/object_detection_yolox_2022nov.onnx) | OpenCV Zoo YOLOX-S, November 2022 FP32 export. [Model notes](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/object_detection_yolox) and [Apache-2.0 terms](https://raw.githubusercontent.com/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/object_detection_yolox/LICENSE). | `c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063` |
| [Save as `chelsea.png`](https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/chelsea.png) | Chelsea by Stefan van der Walt, CC0. [Photo attribution](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea). | `596aa1e7cb875eb79f437e310381d26b338a81c2da23439704a73c4651e8c4bb` |

~~~bash
python -m scripts.detector_replay --model inputs/yolox.onnx --photo inputs/chelsea.png --output demo/detector
~~~

Open `demo/detector/replay.html` to step, scrub or play the annotated frames. Read `demo/detector/detections-and-tracks.json` for bounding boxes, detector scores, local labels and encoded-frame checksums. The source replay timeline advances in 100 ms steps independent of how long inference takes.

## What this verifies

The 24 synthetic frames exercise detection, local association and checksum-verified replay end to end. The JSON records are supplied for [Windows](evidence/detector-replay-windows.json) and [Ubuntu](evidence/detector-replay-ubuntu.json). This candidate uses a small IoU tracker, retaining a last observation through at most two missed frames. It has no embedding, cross-camera identity or motion-prediction model. Overlap and occlusion can lead to missed detections, track fragmentation or label switches. Persistent identity quality remains unevaluated.

The private pipeline's separately recorded ONNX Runtime and ByteTrack benchmarks have a different runtime, tracker and frame count. Their performance numbers do not describe this CPU demo.
