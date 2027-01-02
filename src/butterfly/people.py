"""Faces, people and picture quality, on-device, via Apple's Vision framework (macOS; optional `people` extra).

Per frame: the largest face's share of the frame (`face_area`, 0..1), how many people are in
view (`n_people`: the larger of faces and human bodies) and, on macOS 15 and later, how good a
picture it makes (`beauty`, -1..1) and how hazy it is from a wet or sunlit lens (`smudge`, 0..1). Without Vision (Linux, or the extra
not installed), Butterfly skips these features.
"""

from __future__ import annotations

import sys

import numpy as np


class PeopleDetector:
    def __init__(self):
        import Vision  # noqa: F401  (pyobjc-framework-Vision)
        import Quartz
        from Foundation import NSData  # noqa: F401

        self.Vision, self.NSData, self.Quartz = Vision, NSData, Quartz
        self.extra = [(k, getattr(Vision, c)) for k, c in (("beauty", "VNCalculateImageAestheticsScoresRequest"),
                                                           ("smudge", "VNDetectLensSmudgeRequest")) if hasattr(Vision, c)]
        print("  faces and people: Apple Vision", file=sys.stderr)

    def _image(self, rgb: np.ndarray):
        Q, (h, w) = self.Quartz, rgb.shape[:2]
        raw = np.dstack([rgb, np.full((h, w), 255, np.uint8)]).tobytes()
        src = Q.CGDataProviderCreateWithCFData(self.NSData.dataWithBytes_length_(raw, len(raw)))
        return Q.CGImageCreate(w, h, 8, 32, w * 4, Q.CGColorSpaceCreateWithName(Q.kCGColorSpaceSRGB), Q.kCGImageAlphaNoneSkipLast,
                               src, None, False, Q.kCGRenderingIntentDefault)

    def boxes(self, rgb: np.ndarray) -> tuple[list, list]:
        """-> (faces, bodies), each [(centre x, centre y, width, height)] in 0..1 from the top left."""
        return self._look(rgb)[:2]

    def things(self, rgb: np.ndarray) -> list[tuple[float, float, float, float]]:
        """Objects that stand out from their background (an animal, a bike, a boat): boxes as in `boxes`."""
        import objc

        with objc.autorelease_pool():
            r = self.Vision.VNGenerateObjectnessBasedSaliencyImageRequest.alloc().init()
            handler = self.Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(self._image(rgb), None)
            ok, _ = handler.performRequests_error_([r], None)
            if not ok or not r.results():
                return []
            b = [o.boundingBox() for o in r.results()[0].salientObjects() or []]
            return [(float(q.origin.x + q.size.width / 2), float(1 - q.origin.y - q.size.height / 2), float(q.size.width), float(q.size.height)) for q in b]

    def _look(self, rgb: np.ndarray, extra=()) -> tuple[list, list, dict]:
        import objc

        with objc.autorelease_pool():
            return self._requests(rgb, extra)

    def _requests(self, rgb, extra) -> tuple[list, list, dict]:
        V = self.Vision
        handler = V.VNImageRequestHandler.alloc().initWithCGImage_options_(self._image(rgb), None)
        faces, humans = V.VNDetectFaceRectanglesRequest.alloc().init(), V.VNDetectHumanRectanglesRequest.alloc().init()
        more = {k: c.alloc().init() for k, c in extra}
        ok, _ = handler.performRequests_error_([faces, humans, *more.values()], None)
        if not ok:
            return [], [], {}
        marks = {}
        for k, r in more.items():
            if r.results():
                marks[k] = float(r.results()[0].overallScore() if k == "beauty" else r.results()[0].confidence())
        def box(r):
            b = r.boundingBox()
            return (float(b.origin.x + b.size.width / 2), float(1 - b.origin.y - b.size.height / 2),
                    float(b.size.width), float(b.size.height))
        return [box(r) for r in faces.results() or []], [box(r) for r in humans.results() or []], marks

    def detect(self, frames: np.ndarray) -> dict:
        """frames uint8 [B, H, W, 3] -> {'face_area': [B], 'n_people': [B]} plus 'beauty' and 'smudge' where macOS has them."""
        res = [self._look(f, self.extra) for f in frames]
        out = {"face_area": np.array([max((w * h for _, _, w, h in r[0]), default=0.0) for r in res], float),
               "n_people": np.array([max(len(r[0]), len(r[1])) for r in res], float)}
        for k, _ in self.extra:
            out[k] = np.array([r[2].get(k, 0.0) for r in res], float)
        return out


def load_people(enabled: bool):
    """-> (PeopleDetector or None, cache-tag suffix). None off macOS or without the extra."""
    if not enabled or sys.platform != "darwin":
        return None, ""
    try:
        return PeopleDetector(), "+vn"
    except ImportError:
        return None, ""
