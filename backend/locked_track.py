"""Follow one marked robot with a box that keeps the size the user drew.

Robot detections often merge two or three robots that touch into one box, and
nearby robots look alike, so a tracker that adopts detection boxes grows and
switches robots. This tracker only ever moves a fixed-size box:

- Each sample it proposes positions: the centers of robot detections about the
  robot's size, the best-matching spots inside merged detections, and where the
  robot's own corner features moved (optical flow).
- A position must be reachable from the last one (speed gate) and is scored on
  appearance (color histogram against the robot's gallery) and, when the shared
  identity model knows the team, on that model's raw probability.
- When two different positions score about the same, it does not guess: it
  coasts on optical flow. After a long miss it reports the robot as lost and
  only reacquires on a confident appearance and identity match or a plate read.
"""
import cv2 as cv
import numpy as np

MERGED = 1.7      # a detection this many times the robot's area holds more than one robot
GATE = .7         # reach per sample, in robot diagonals, before widening while missed
WIDEN = .25       # extra reach per missed sample
LOST_AFTER = 25   # samples without support before the robot is reported lost
FLOW_ONLY = 20    # samples optical flow may carry the box without a robot detection agreeing
LOOKS_LIKE = .35  # minimum appearance match for a detection position without identity support
IDENTITY = .8     # weight of the shared identity model's probability
MARGIN = .12      # a winner must beat a distant runner-up by this score


def _hist(frame, box):
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = (np.clip(box, 0, 1) * (w, h, w, h)).astype(int)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    hsv = cv.cvtColor(frame[y0:y1, x0:x1], cv.COLOR_BGR2HSV)
    hist = cv.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
    return cv.normalize(hist, hist).flatten()


def _similar(gallery, hist):
    if hist is None or not gallery:
        return 0.
    return max(1 - cv.compareHist(ref, hist, cv.HISTCMP_BHATTACHARYYA) for ref in gallery)


class LockedTrack:
    def __init__(self, frame, box, classify=None):
        box = np.asarray(box, float)
        self.size = box[2:] - box[:2]
        self.center = (box[:2] + box[2:]) / 2
        self.velocity = np.zeros(2)
        self.classify = classify
        self.seed = _hist(frame, box)
        self.gallery = [self.seed] if self.seed is not None else []
        self.gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        self.template = self._patch(self.gray, self.center)
        self.missed = 0
        self.accepted = 0
        self.unsupported = 0
        self.identity_frames = self.recovery_frames = 0  # reported like the multi-robot tracker

    @property
    def diagonal(self):
        return float(np.hypot(*self.size))

    def box_at(self, point):
        return np.concatenate([point - self.size / 2, point + self.size / 2])

    @property
    def box(self):
        return None if self.missed > LOST_AFTER else np.clip(self.box_at(self.center), 0, 1)

    def _flow(self, gray):
        """Where the robot's corner features moved, or None."""
        h, w = gray.shape
        x0, y0, x1, y1 = (np.clip(self.box_at(self.center), 0, 1) * (w, h, w, h)).astype(int)
        mask = np.zeros_like(gray)
        mask[y0:y1, x0:x1] = 255
        points = cv.goodFeaturesToTrack(self.gray, maxCorners=40, qualityLevel=.02, minDistance=4, mask=mask)
        if points is None or len(points) < 5:
            return None
        moved, ok, _ = cv.calcOpticalFlowPyrLK(self.gray, gray, points, None)
        if moved is None:
            return None
        back, ok_back, _ = cv.calcOpticalFlowPyrLK(gray, self.gray, moved, None)
        good = (ok.ravel() == 1) & (ok_back.ravel() == 1) & (np.linalg.norm((back - points).reshape(-1, 2), axis=1) < 1.5)
        if good.sum() < 5:
            return None
        delta = np.median((moved - points).reshape(-1, 2)[good], axis=0) / (w, h)
        return self.center + delta

    def _patch(self, gray, point):
        h, w = gray.shape
        x0, y0, x1, y1 = (np.clip(self.box_at(point), 0, 1) * (w, h, w, h)).astype(int)
        patch = gray[y0:y1, x0:x1]
        return patch.copy() if patch.shape[0] >= 8 and patch.shape[1] >= 8 else None

    def _template(self, gray, predicted, reach):
        """Best match of the robot's last trusted look around where it should be (detector misses)."""
        if self.template is None:
            return None
        h, w = gray.shape
        th, tw = self.template.shape
        cx, cy = predicted * (w, h)
        pad = reach * max(w, h)
        x0, y0 = int(max(0, cx - tw / 2 - pad)), int(max(0, cy - th / 2 - pad))
        x1, y1 = int(min(w, cx + tw / 2 + pad)), int(min(h, cy + th / 2 + pad))
        window = gray[y0:y1, x0:x1]
        if window.shape[0] < th or window.shape[1] < tw:
            return None
        _, quality, _, (x, y) = cv.minMaxLoc(cv.matchTemplate(window, self.template, cv.TM_CCOEFF_NORMED))
        if quality < .5:
            return None
        return np.array(((x0 + x + tw / 2) / w, (y0 + y + th / 2) / h))

    def _inside(self, frame, detection):
        """Best robot-sized spots inside a merged detection, by appearance."""
        x0, y0, x1, y1 = detection
        sw, sh = self.size
        spots = []
        for cx in np.linspace(x0 + sw / 2, max(x0 + sw / 2, x1 - sw / 2), 5):
            for cy in np.linspace(y0 + sh / 2, max(y0 + sh / 2, y1 - sh / 2), 3):
                spots.append(np.array((cx, cy)))
        scored = sorted(((_similar(self.gallery, _hist(frame, self.box_at(s))), i) for i, s in enumerate(spots)), reverse=True)
        return [spots[i] for _, i in scored[:2]]

    def step(self, frame, detections, anchor=None, vetoes=()):
        """Advance one sample. Returns the fixed-size box, or None while the robot is lost.

        `vetoes` are robots whose plate reads as another team: if the box sits on one it
        is dropped at once, and no candidate inside one is taken.
        """
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        area = float(self.size[0] * self.size[1])
        on_other = lambda point: any(v[0] <= point[0] <= v[2] and v[1] <= point[1] <= v[3] for v in vetoes)
        if anchor is None and on_other(self.center):
            self.missed, self.velocity, self.unsupported = LOST_AFTER + 1, np.zeros(2), 0
        if anchor is not None:
            anchor = np.asarray(anchor, float)
            if len(anchor) == 2:
                # A plate read: the robot is where its number is.
                return self._accept(frame, gray, anchor, trusted=True)
            if (anchor[2] - anchor[0]) * (anchor[3] - anchor[1]) <= MERGED * area:
                return self._accept(frame, gray, (anchor[:2] + anchor[2:]) / 2, trusted=True)
        # Flow alone can hold the box on static background; it only bridges short detection gaps.
        flow = self._flow(gray) if self.missed <= LOST_AFTER and self.unsupported < FLOW_ONLY else None
        candidates = [] if flow is None else [("flow", flow)]
        for box in detections:
            box = np.asarray(box, float)
            if (box[2] - box[0]) * (box[3] - box[1]) <= MERGED * area:
                candidates.append(("detection", (box[:2] + box[2:]) / 2))
            else:
                candidates += [("inside", spot) for spot in self._inside(frame, box)]
        candidates = [(kind, point) for kind, point in candidates if not on_other(point)]
        lost = self.missed > LOST_AFTER
        predicted = self.center + self.velocity
        reach = (GATE + WIDEN * min(self.missed, 12)) * self.diagonal
        if not lost:
            candidates = [(kind, point) for kind, point in candidates if np.linalg.norm(point - predicted) <= reach]
        if not candidates:
            return self._miss(gray)
        boxes = [self.box_at(point) for _, point in candidates]
        looks = [_similar(self.gallery, _hist(frame, box)) for box in boxes]
        identity = list(self.classify(frame, [np.clip(b, 0, 1) for b in boxes])) if self.classify else [None] * len(boxes)
        scores = []
        for (kind, point), look, known in zip(candidates, looks, identity):
            distance = np.linalg.norm(point - predicted) / self.diagonal
            score = look - .35 * distance + (IDENTITY * known if known is not None else 0) + (.08 if kind == "flow" else 0)
            scores.append(score)
        order = np.argsort(scores)[::-1]
        best = order[0]
        point, look, known = candidates[best][1], looks[best], identity[best]
        if lost:
            # Reacquire only on a confident match: never jump to the nearest robot.
            if look < .62 or (known is not None and known < .5):
                return self._miss(gray)
        for other in order[1:]:
            far = np.linalg.norm(candidates[other][1] - point) > .45 * self.diagonal
            if far and scores[best] - scores[other] < MARGIN:
                # Two robots fit about equally: hold on the robot's own motion instead of guessing.
                if flow is not None and not lost:
                    return self._accept(frame, gray, flow, trusted=False, supported=False)
                return self._miss(gray)
        if look < LOOKS_LIKE and (known is None or known < .3) and candidates[best][0] != "flow":
            return self._miss(gray)
        return self._accept(frame, gray, point, trusted=look >= .6 or (known is not None and known >= .6),
                            supported=candidates[best][0] != "flow")

    def _accept(self, frame, gray, point, trusted, supported=True):
        point = np.asarray(point, float)
        self.unsupported = 0 if supported else self.unsupported + 1
        if self.missed <= LOST_AFTER:
            self.velocity = .6 * self.velocity + .4 * (point - self.center)
        else:
            self.velocity = np.zeros(2)
        self.center = point
        self.gray = gray
        self.missed = 0
        self.accepted += 1
        if trusted and supported and self.accepted % 5 == 0:
            self.template = self._patch(gray, point) if self._patch(gray, point) is not None else self.template
        if trusted and self.accepted % 10 == 0:
            hist = _hist(frame, self.box_at(point))
            if hist is not None and _similar([self.seed], hist) >= .5:
                self.gallery = (self.gallery + [hist])[-8:]
                if self.seed is not None and self.seed is not self.gallery[0]:
                    self.gallery = [self.seed] + [g for g in self.gallery if g is not self.seed][-7:]
        return self.box

    def _miss(self, gray):
        self.missed += 1
        self.unsupported = 0
        self.gray = gray
        if self.missed <= LOST_AFTER:
            self.center = self.center + self.velocity * .5
            self.velocity *= .5
        return self.box
