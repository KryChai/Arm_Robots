"""Measure the association stages of the pinned Ultralytics ByteTrack."""

from ultralytics.trackers.byte_tracker import BYTETracker

from app.core.timing import StageTimings


class TimedByteTracker(BYTETracker):
    def update(self, results, *, timings: StageTimings):
        self._timings = timings
        try:
            return super().update(results)
        finally:
            self._timings = None

    def multi_predict(self, tracks):
        with self._timings.measure("bytetrack_kalman_ms"):
            super().multi_predict(tracks)

    def _first_association(self, strack_pool, detections, activated_stracks, refind_stracks):
        with self._timings.measure("bytetrack_high_match_ms"):
            return super()._first_association(strack_pool, detections, activated_stracks, refind_stracks)

    def _second_association(self, strack_pool, u_track, detections_second, activated, refind, lost):
        with self._timings.measure("bytetrack_low_match_ms"):
            super()._second_association(strack_pool, u_track, detections_second, activated, refind, lost)

    def _unconfirmed_association(self, unconfirmed, u_detection, detections, activated, removed):
        with self._timings.measure("bytetrack_confirm_ms"):
            return super()._unconfirmed_association(unconfirmed, u_detection, detections, activated, removed)

    def _init_new_tracks(self, u_detection, detections, activated, refind=None):
        with self._timings.measure("bytetrack_init_ms"):
            super()._init_new_tracks(u_detection, detections, activated, refind)
