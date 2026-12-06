from scripts.detector_replay import SessionTracker


def test_association_is_one_to_one_when_detection_order_changes():
    tracker = SessionTracker()
    tracker.assign(0, [([10, 10, 20, 20], 0.9), ([100, 100, 20, 20], 0.8)])
    observations = tracker.assign(1, [([99, 100, 20, 20], 0.7), ([12, 10, 20, 20], 0.9)])
    assert [item['local_label'] for item in observations] == [2, 1]


def test_short_gap_preserves_the_local_label_but_expired_label_is_not_reused():
    tracker = SessionTracker()
    detection = [([10, 10, 20, 20], 0.9)]
    assert tracker.assign(0, detection)[0]['local_label'] == 1
    assert tracker.assign(1, []) == []
    assert tracker.assign(2, []) == []
    assert tracker.assign(3, detection)[0]['local_label'] == 1
    assert tracker.assign(7, detection)[0]['local_label'] == 2
