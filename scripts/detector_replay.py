"""Run CPU YOLOX and session-local tracking on a generated two-object scene."""

import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
from uuid import UUID

import cv2
import numpy as np

from aegis.sensors import FrameArtifactStore, FrameDecoder, ReplayClock
from aegis.sensors.types import SourceFrame, SourceKind, TimestampConfidence, TimestampDerivation


MODEL_SHA = 'c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063'
PHOTO_SHA = '596aa1e7cb875eb79f437e310381d26b338a81c2da23439704a73c4651e8c4bb'
FRAME_COUNT = 24
FRAME_INTERVAL_NS = 100_000_000


def checked_path(path, expected_hash):
    if sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f'Unexpected SHA-256 for {path.name}')
    return str(path)


class CatDetector:
    """Decode the OpenCV Zoo YOLOX 640px output and retain the COCO cat class."""

    def __init__(self, model):
        self.net = cv2.dnn.readNetFromONNX(checked_path(model, MODEL_SHA))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        grids, strides = [], []
        for stride in (8, 16, 32):
            y, x = np.indices((640 // stride, 640 // stride))
            grids.append(np.column_stack((x.ravel(), y.ravel())))
            strides.append(np.full((x.size, 1), stride))
        self.grid = np.concatenate(grids)
        self.strides = np.concatenate(strides)

    def detect(self, frame):
        padded = np.full((640, 640, 3), 114, dtype=np.uint8)
        padded[:frame.shape[0], :frame.shape[1]] = frame
        self.net.setInput(cv2.dnn.blobFromImage(padded))
        raw = self.net.forward()[0]
        cat_class = 15
        scores = raw[:, 4] * raw[:, 5 + cat_class]
        keep = (scores >= 0.35) & (raw[:, 5:].argmax(axis=1) == cat_class)
        centers = (raw[keep, :2] + self.grid[keep]) * self.strides[keep]
        sizes = np.exp(raw[keep, 2:4]) * self.strides[keep]
        minimum = np.maximum(centers - sizes / 2, 0).astype(int)
        maximum = np.minimum(centers + sizes / 2, (frame.shape[1], frame.shape[0])).astype(int)
        boxes = np.column_stack((minimum, maximum - minimum))
        valid = (boxes[:, 2:] > 0).all(axis=1)
        boxes, confidences = boxes[valid].tolist(), scores[keep][valid].tolist()
        kept = cv2.dnn.NMSBoxes(boxes, confidences, 0.35, 0.5)
        return [(boxes[index], confidences[index]) for index in kept]


def overlap(first, second):
    x, y, w, h = first
    a, b, v, k = second
    area = max(0, min(x + w, a + v) - max(x, a)) * max(0, min(y + h, b + k) - max(y, b))
    return area / (w * h + v * k - area)


class SessionTracker:
    """Assign boxes one-to-one by IoU, retaining candidates across two missed frames."""

    def __init__(self):
        self.last_seen = {}
        self.next_label = 1

    def assign(self, index, detections):
        self.last_seen = {key: item for key, item in self.last_seen.items() if index - item[1] <= 3}
        candidates = sorted(
            (-overlap(old_box, box), key, position)
            for key, (old_box, _) in self.last_seen.items()
            for position, (box, _) in enumerate(detections)
        )
        assigned, used = {}, set()
        for negative_iou, key, position in candidates:
            if negative_iou > -0.25:
                break
            if key not in used and position not in assigned:
                assigned[position] = key
                used.add(key)
        visible = []
        for position, (box, score) in enumerate(detections):
            key = assigned.get(position)
            if key is None:
                key = self.next_label
                self.next_label += 1
            self.last_seen[key] = (box, index)
            visible.append({'local_label': key, 'box_xywh': box, 'confidence': round(score, 6)})
        return visible


def render_scene(tiles, index):
    frame = np.full((480, 640, 3), (58, 67, 73), dtype=np.uint8)
    progress = index / (FRAME_COUNT - 1)
    positions = ((round(20 + 389 * progress), round(82 + 70 * progress)),
                 (round(435 - 392 * progress), round(183 - 32 * progress)))
    for (x, y), image in zip(positions, tiles, strict=True):
        height, width = image.shape[:2]
        frame[y:y + height, x:x + width] = image
    if 8 <= index < 12:
        cv2.rectangle(frame, (283, 110), (319, 286), (39, 45, 49), -1)
    return frame


def build_demo(model, photo, output):
    cv2.setNumThreads(2)
    detector = CatDetector(model)
    image = cv2.imread(checked_path(photo, PHOTO_SHA))
    tiles = (cv2.resize(image, (198, 162), interpolation=cv2.INTER_AREA),
             cv2.resize(cv2.flip(image, 1), (174, 143), interpolation=cv2.INTER_AREA))
    tracker = SessionTracker()
    output.mkdir(parents=True, exist_ok=True)
    clock = ReplayClock(deterministic_no_wait=True)
    clock.start(0)
    decoder = FrameDecoder()
    store = FrameArtifactStore(output / 'frames')
    mission = UUID('10000000-0000-0000-0000-000000000002')
    measured, rendered = [], []
    for index in range(FRAME_COUNT):
        frame = render_scene(tiles, index)
        tracks = tracker.assign(index, detector.detect(frame))
        for track in tracks:
            x, y, w, h = track['box_xywh']
            label = track['local_label']
            color = ((95, 227, 239), (102, 222, 142), (237, 175, 129))[(label - 1) % 3]
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f'Local track {label}', (x, max(14, y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)
        decoded = decoder.decode(SourceFrame(
            source_id='synthetic-crossing', source_kind=SourceKind.SYNTHETIC, frame_index=index,
            source_timestamp_ns=index * FRAME_INTERVAL_NS, timestamp_derivation=TimestampDerivation.SYNTHETIC_FRAME_RATE,
            timestamp_confidence=TimestampConfidence.HIGH, pixels=frame, is_simulation=True,
        ))
        time = clock.tick(decoded.source_timestamp_ns)
        artifact = store.store(decoded, mission_id=mission, sensor_id='synthetic-crossing')
        content = store.read_verified(artifact.relative_path, artifact.reference.sha256)
        row = {'time_ms': time.replay_timestamp_ns / 1_000_000, 'digest': artifact.reference.sha256}
        measured.append(row | {'detections': len(tracks), 'local_tracks': tracks})
        rendered.append(row | {'image': 'data:image/png;base64,' + base64.b64encode(content).decode('ascii')})
    two_visible = sum(len(row['local_tracks']) >= 2 for row in measured)
    if not two_visible:
        raise RuntimeError('Expected simultaneous detections and local tracks in the synthetic crossing')
    template = Path(__file__).with_name('viewer.html').read_text(encoding='utf-8')
    template = template.replace('12 generated frames', f'{FRAME_COUNT} annotated crossing frames')
    template = template.replace('width="320" height="240"', 'width="640" height="480"')
    template = template.replace('max="12"', f'max="{FRAME_COUNT}"')
    (output / 'replay.html').write_text(template.replace('__FRAME_DATA__', json.dumps(rendered)), encoding='utf-8')
    evidence = {'opencv': cv2.__version__, 'frames': FRAME_COUNT, 'verified_checksums': len(rendered),
                'frames_with_two_or_more_local_tracks': two_visible, 'model_sha256': MODEL_SHA,
                'photo_sha256': PHOTO_SHA, 'persistent_identity_quality': 'unevaluated', 'per_frame': measured}
    (output / 'detections-and-tracks.json').write_text(json.dumps(evidence, indent=2) + '\n', encoding='utf-8')
    print(f'{FRAME_COUNT} verified replay frames, {two_visible} with at least two local tracks')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--photo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build_demo(args.model, args.photo, args.output)
