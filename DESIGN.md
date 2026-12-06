# Perception, local association and verified replay

The wider AEGIS-4D research objective is to maintain a world state that can be updated as observations arrive, with explicit uncertainty and evidence. This standalone edition tests a narrower path that a reviewer can reproduce on a CPU. The private world model, research methods and persistent-identity work are outside this snapshot.

~~~mermaid
flowchart TD
    A["Verified CC0 photo and generated crossing"]
    B["Frame index and synthetic timestamp"]
    C["YOLOX-S CPU detection and box filtering"]
    D["Session-local IoU association"]
    E["Annotated image and frame-level records"]
    F["Decode and deterministic replay clock"]
    G["Atomic frame store and SHA-256 check"]
    H["Offline viewer and JSON evidence"]
    A --> B --> C --> D --> E --> F --> G --> H
~~~

| Stage | What happens |
| --- | --- |
| Acquire | The runner checks the separately obtained ONNX model and photo against the known SHA-256 values before loading them. It generates two crossing image instances and inserts a short scripted occlusion. |
| Detect | OpenCV DNN runs FP32 YOLOX-S on the CPU. The runner decodes candidate boxes, uses the cat-class scores and applies suppression before association. |
| Associate | The tracker computes intersection over union against recently observed boxes, assigns detections one-to-one and allocates session-local labels to unmatched boxes. It retains a prior observation through two missed frames. Its display uses current detections only. |
| Replay | Each annotated synthetic frame uses a source timestamp on a 100 ms timeline. The decoder converts it to the frame contract and the replay clock calculates offsets. The frame store encodes and verifies the PNG bytes using SHA-256 before the offline viewer consumes them. |
| Inspect | Play, pause, seek or step. Inspect per-frame box, score and local label records with digest and time. The run qualified 24 checksummed frames on each platform and 20 frames on each with at least two labelled detections. |

The 100 ms timeline is simulated. It does not measure inference latency. The frame digest detects changes in stored bytes; it does not verify detection or identity accuracy or prove a real-world observation.

## Keep the measured boundaries distinct

| Evidence | Detector and tracker | What can be quoted |
| --- | --- | --- |
| This candidate | OpenCV DNN YOLOX-S on CPU and minimal IoU association | 24 verified frames, 20 with two or more labelled detections, on Windows and Ubuntu. |
| Recorded private crossing | ONNX Runtime YOLOX-S FP32 and separate ByteTrack implementation | Detector-only CUDA 36.33–37.43 FPS. Integrated CUDA 34.07–37.46 FPS. Different synchronous measurements using 48 inputs, host-visible detections and no rendering/encoding. |
| Earlier paced service | Private CPU service with asynchronous inference | Capture, processing and preview polling near 30 FPS. Actual detector inference 1.72 FPS. 223 freshness drops and zero capture-level dropped frames. |

Local IoU labels can switch or fragment after overlap, occlusion or missing detections. ByteTrack's local output includes predictions. Neither record qualifies persistent physical identity. A follow-up would use an approved, held-out occlusion benchmark with known object identities, compare declared association baselines and measure misses, switches and fragmentation separately from throughput. A different validation gate would cover distribution shifts and sensor support before making broader world-state claims.

[Acquire inputs and reproduce](DETECTOR_REPLAY.md) · [Recorded validation](VALIDATION.md) · [Provenance](PROVENANCE.md)
