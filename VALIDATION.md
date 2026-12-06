# Validation boundaries

This source snapshot runs a local replay demonstration with a separate, minimal detector and session-local tracker. The private AEGIS application has additional API, tracking and research components; those are outside this snapshot.

| Evidence | What was checked |
| --- | --- |
| Synthetic replay core | Decoder, deterministic clock, atomic storage and digest-verified artifact retrieval |
| Standalone detector | 24 generated crossing frames in a separately downloaded, hash-verified YOLOX-S setup on CPU |
| Local tracking | One-to-one IoU associations. At least two detections labelled in 20 of 24 frames on both Windows and Ubuntu |
| Viewer | Step, seek, play, pause and digest display checked in Chrome |
| Research evidence | Separate ONNX Runtime and ByteTrack recordings, with timings and scope in the README |
| Limits | No ground-truth persistent-identity score, cross-camera validation or deployment claim |

![Visible local track outputs by replay frame for one synthetic crossing](evidence/detector-replay-counts.png)

The plot uses [Windows frame-level evidence](evidence/detector-replay-windows.json). The [Ubuntu record](evidence/detector-replay-ubuntu.json) supplies the same measured counts. The replay interval is 100 milliseconds of simulated time and independent of CPU inference speed. Dropped frames in the separately reported service experiment have different counters at capture and freshness boundaries.

A future experiment should use a separately approved, licensed ground-truth split with entrances, scale changes and occlusions. Compare simple IoU with a declared baseline using track fragmentation and association errors. This candidate measures detection, local labelling and replay only.
