# Provenance and release scope

This proposal contains an allowlisted replay subset. The clock, queue, frame store, decoder and related contracts originate in AEGIS-4D. Configuration and domain contract definitions were reduced to their replay dependencies. The viewer and script exercise those existing components using generated frames. The test assets are numeric or synthetic.

YOLOX-S and ByteTrack are third-party components used in the separately recorded benchmark. The benchmark JSON documents measured outputs. This snapshot contains no detector/tracker weights, datasets, private dashboard source, research services, history or historical media. Original project materials outside this scope remain private.

Third-party dependencies retain their own terms. A public code reuse license has not been granted. For this excerpt, reserve rights until ownership and intended reuse are confirmed. Apache-2.0 is a reasonable option if the owner later wants outside contributions and intentionally approves its patent terms.


The added detector demo uses the OpenCV Zoo YOLOX-S output format and the same CC0 Chelsea photograph. It fetches both assets directly from their original published sources. The compact IoU example is separate from the private benchmark adapter. See [detector asset attribution and hashes](DETECTOR_REPLAY.md).
