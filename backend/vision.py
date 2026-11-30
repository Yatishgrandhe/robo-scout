"""Single-camera visual evidence extraction. Rule calls remain reviewable."""
import math
from copy import copy
from dataclasses import dataclass, field
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment

from .camera import CameraRegistration
from .field_detection import detect_field
from .locked_track import LockedTrack
from .flowers import (BALL_HUES, FlowerVisit, early_flower_nectar, final_flowers, flower_at, flower_detections,
                      merge_flower_detections, observe_flower, settled_in_flower, trained_flower_detections)
from .robot_recovery import AppearanceRecovery
from .rules import event
from .track_refinement import refine_roster

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
BALLS = {"pollen", "red_nectar", "blue_nectar"}
FINAL_ZONES = {"cell": ("cell_ball", "§10.5.1"), "garden": ("garden_ball", "§10.5.3")}


def center(box):
    return np.array(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))


def rect(box, width, height):
    return np.rint(np.array(box) * (width, height, width, height)).astype(int)


def inside(point, box, pad=0):
    return box[0] - pad <= point[0] <= box[2] + pad and box[1] - pad <= point[1] <= box[3] + pad


def iou(a, b):
    area = lambda z: max(0, z[2] - z[0]) * max(0, z[3] - z[1])
    overlap = area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    return overlap / max(area(a) + area(b) - overlap, 1e-8)


def signature(frame, box):
    """Color layout of a robot: hue-saturation-value histograms of its top and bottom halves."""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = rect(box, w, h)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    hsv = cv.cvtColor(frame[y0:y1, x0:x1], cv.COLOR_BGR2HSV)
    middle = hsv.shape[0] // 2
    halves = [cv.calcHist([part], [0, 1, 2], None, [18, 3, 3], [0, 180, 0, 256, 0, 256]).ravel()
              for part in (hsv[:middle], hsv[middle:])]
    return np.concatenate([half / max(half.sum(), 1) for half in halves]).astype(np.float32)


def robot_crop(frame, box, size=128, pad=.12):
    """A square crop around a robot box, the input of the team identity classifier."""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = np.array(box) * (w, h, w, h)
    side = max(x1 - x0, y1 - y0) * (1 + 2 * pad)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    a, b = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    c, d = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    if c - a < 4 or d - b < 4:
        return np.zeros((size, size, 3), np.uint8)
    return cv.resize(frame[b:d, a:c], (size, size), interpolation=cv.INTER_AREA)


class TeamClassifier:
    """Probability that each robot box is one team.

    models/identity-<team>.pt is a two-class model ("team" and "other");
    models/identity.pt has one class per team it was trained on.
    """

    def __init__(self, weights, device, team="team", roster=()):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.device = device
        self.index = next(key for key, name in self.model.names.items() if name == team)
        self.size = int(getattr(self.model, "overrides", {}).get("imgsz") or 128)
        # With a shared model, only the robots in this match compete: the
        # probability is renormalized over the roster teams the model knows.
        known = {name: key for key, name in self.model.names.items()}
        self.rivals = sorted({known[t] for t in roster if t in known} | {self.index}) if roster else None

    def __call__(self, frame, boxes):
        if not boxes:
            return []
        results = self.model.predict([robot_crop(frame, box) for box in boxes], imgsz=self.size,
                                     device=self.device, verbose=False)
        scores = []
        for result in results:
            probs = result.probs.data
            if self.rivals is not None:
                total = float(sum(probs[i] for i in self.rivals))
                scores.append(float(probs[self.index]) / total if total > 0 else 0.)
            else:
                scores.append(float(probs[self.index]))
        return scores


class PlateReader:
    """Read robot team-number plates with Tesseract and anchor tracks to them.

    A team number read on a detected robot is the strongest identity evidence
    in a side view: appearance classifiers confuse similar robots, plates do not.
    Only roster numbers count, and a reading must repeat (`persist`) before a
    track is moved.
    """

    def __init__(self, roster, every=15, persist=2):
        import shutil
        self.binary = shutil.which("tesseract")
        self.roster = {team.strip(): team for team in roster}
        self.every, self.persist = every, persist
        self.calls, self.seen, self.anchors, self.reads = 0, {}, 0, 0
        # Robots whose plate repeatedly reads as another team: a track must not sit on them.
        self.others, self.vetoes, self.last_others, self.agreed = {}, [], set(), set()
        self.where, self.points = {}, {}

    @property
    def available(self):
        return self.binary is not None and len(self.roster) >= 1

    def _ocr(self, image, mode):
        import subprocess
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".png") as handle:
            cv.imwrite(handle.name, image)
            try:
                return subprocess.run([self.binary, handle.name, "-", "--psm", mode, "-c",
                                       "tessedit_char_whitelist=0123456789"],
                                      capture_output=True, text=True, timeout=10).stdout.split()
            except (OSError, subprocess.SubprocessError):
                return []

    def _plates(self, image):
        """Words read on pink or blue plate-colored patches: small plates read far better on their own."""
        hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
        pink = cv.inRange(hsv, (150, 70, 90), (179, 255, 255)) | cv.inRange(hsv, (0, 90, 90), (6, 255, 255))
        blue = cv.inRange(hsv, (88, 90, 70), (112, 255, 255))
        words, self.where = [], {}
        for mask in (pink, blue):
            mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            for contour in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
                x, y, w, h = cv.boundingRect(contour)
                if w * h < 120 or not 1.4 <= w / max(h, 1) <= 6:
                    continue
                patch = cv.cvtColor(image[max(0, y - 2):y + h + 2, max(0, x - 2):x + w + 2], cv.COLOR_BGR2GRAY)
                patch = cv.resize(patch, None, fx=5, fy=5, interpolation=cv.INTER_CUBIC)
                _, binary = cv.threshold(patch, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
                for plate, fill in ((binary, 255), (255 - binary, 0)):
                    read = self._ocr(cv.copyMakeBorder(plate, 20, 20, 20, 20, cv.BORDER_CONSTANT, value=fill), "7")
                    words += read
                    for word in read:
                        self.where[word] = ((x + w / 2) / image.shape[1], (y + h / 2) / image.shape[0])
        return words

    def read(self, image):
        found, others = set(), set()
        self.where = {}
        words = self._plates(image)
        if not words:
            gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
            gray = cv.resize(gray, None, fx=4, fy=4, interpolation=cv.INTER_CUBIC)
            _, binary = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
            words = self._ocr(binary, "11") + self._ocr(255 - binary, "11")
        # Both polarities reading the same number on a plate patch is a confirmed read.
        self.agreed = {word for word in words if words.count(word) >= 2}
        if words:
            for word in words:
                mine = {team for number, team in self.roster.items() if number in word}
                found.update(mine)
                # A clear 4-6 digit number unrelated to any roster team is another robot's plate.
                if not mine and 4 <= len(word) <= 6 and not any(word in n or n in word for n in self.roster):
                    others.add(word)
        self.last_others = others if not found else set()
        return found if len(found) == 1 else set()

    def check(self, native, detections, time):
        """Return {team: box} for robots whose plate was read in at least `persist` recent checks."""
        self.calls += 1
        if self.calls % self.every:
            return {}
        h, w = native.shape[:2]
        anchors = {}
        self.vetoes, self.points = [], {}
        for box in detections:
            x0, y0, x1, y1 = (np.asarray(box) * (w, h, w, h)).astype(int)
            if x1 - x0 < 12 or y1 - y0 < 12:
                continue
            teams = self.read(native[y0:y1, x0:x1])
            for number in self.last_others:
                last = self.others.get(number)
                count = last[1] + 1 if last and time - last[0] < 3 and iou(last[2], box) > .2 else 1
                count += self.persist * (number in self.agreed)
                self.others[number] = (time, count, box)
                if count >= self.persist:
                    self.vetoes.append(np.asarray(box))
            if len(teams) != 1:
                continue
            team = teams.pop()
            self.reads += 1
            last = self.seen.get(team)
            count = last[1] + 1 if last and time - last[0] < 3 and iou(last[2], box) > .2 else 1
            count += self.persist * any(team.strip() in word for word in self.agreed)
            self.seen[team] = (time, count, box)
            if count >= self.persist:
                anchors[team] = np.asarray(box)
                spot = next((xy for word, xy in self.where.items() if team.strip() in word), None)
                if spot is not None:
                    # Where on the frame the plate itself was read: precise even when the detection merges robots.
                    self.points[team] = np.array((box[0] + spot[0] * (box[2] - box[0]), box[1] + spot[1] * (box[3] - box[1])))
        return anchors


def similarity(gallery, candidate):
    if candidate is None or not gallery:
        return 0.
    return max(1 - cv.compareHist(reference, candidate, cv.HISTCMP_BHATTACHARYYA) for reference in gallery)


class Identity:
    """Pick the seeded robot among robot detections by appearance.

    The seed signature is permanent. Signatures from frames where the
    track and a detection agree are added so lighting and pose can change.
    A detection is chosen only when it clearly beats every other robot.
    """

    def __init__(self, frame, box, keep=8):
        self.seed = signature(frame, box)
        self.recent = []
        self.keep = keep

    @property
    def gallery(self):
        return [sig for sig in [self.seed, *self.recent] if sig is not None]

    def confirm(self, frame, box):
        sig = signature(frame, box)
        if sig is not None:
            self.recent = (self.recent + [sig])[-self.keep:]

    def choose(self, frame, boxes, minimum=.55, margin=.08):
        scored = sorted(((similarity(self.gallery, signature(frame, box)), index) for index, box in enumerate(boxes)),
                        reverse=True)
        if not scored or scored[0][0] < minimum:
            return None, 0.
        if len(scored) > 1 and scored[0][0] - scored[1][0] < margin:
            return None, scored[0][0]
        return boxes[scored[0][1]], scored[0][0]


class RobotTrack:
    """Follow the user-seeded robot and leave gaps if its appearance cannot be found."""

    def __init__(self, gray, box, contour=None):
        self.gray = gray
        self.box = box
        h, w = gray.shape
        x0, y0, x1, y1 = rect(box, w, h)
        self.template = gray[y0:y1, x0:x1].copy()
        self.contour = contour
        self.points = self.features(gray)
        self.misses = 0

    def features(self, gray):
        if self.box is None:
            return None
        mask = np.zeros(gray.shape, np.uint8)
        if self.contour is not None:
            polygon = np.rint(np.array(self.contour) * gray.shape[::-1]).astype(np.int32)
            cv.fillPoly(mask, [polygon], 255)
        else:
            x0, y0, x1, y1 = rect(self.box, *gray.shape[::-1])
            cv.rectangle(mask, (x0, y0), (x1 - 1, y1 - 1), 255, -1)
        return cv.goodFeaturesToTrack(gray, maxCorners=55, qualityLevel=.015, minDistance=4, mask=mask)

    def advance(self, gray, boxes):
        h, w = gray.shape
        estimate = None
        if self.points is not None and self.misses == 0:
            moving, ok, _ = cv.calcOpticalFlowPyrLK(self.gray, gray, self.points, None)
            if moving is not None:
                back, ok_back, _ = cv.calcOpticalFlowPyrLK(gray, self.gray, moving, None)
                if back is not None:
                    moving = moving.reshape(-1, 2)
                    back = back.reshape(-1, 2)
                    original = self.points.reshape(-1, 2)
                    valid = (ok.ravel() == 1) & (ok_back.ravel() == 1)
                    valid &= np.linalg.norm(back - original, axis=1) < 1.6
                    if valid.sum() >= 5:
                        delta = np.median(moving[valid] - original[valid], axis=0)
                        if np.linalg.norm(delta / (w, h)) < .10:
                            estimate = np.clip(self.box + np.tile(delta / (w, h), 2), 0, 1)
        # A detector may refine an active track, but proximity alone cannot reacquire identity.
        if estimate is not None and boxes:
            best = max(boxes, key=lambda box: iou(box, estimate))
            if iou(best, estimate) > .52:
                estimate = .70 * estimate + .30 * best
        if estimate is None and self.template.size and self.misses < 16:
            x0, y0, x1, y1 = rect(self.box, w, h)
            pad = int(min(w, h) * (.055 + min(self.misses, 8) * .01))
            left, top = max(0, x0 - pad), max(0, y0 - pad)
            crop = gray[top:min(h, y1 + pad), left:min(w, x1 + pad)]
            if all(a >= b for a, b in zip(crop.shape, self.template.shape)):
                _, quality, _, (x, y) = cv.minMaxLoc(cv.matchTemplate(crop, self.template, cv.TM_CCOEFF_NORMED))
                th, tw = self.template.shape
                if quality > .69:
                    estimate = np.array((left + x, top + y, left + x + tw, top + y + th)) / (w, h, w, h)
        self.gray = gray
        if estimate is None:
            self.misses += 1
            self.points = None
            return None
        if self.contour is not None:
            shift = center(estimate) - center(self.box)
            self.contour = np.clip(np.array(self.contour) + shift, 0, 1)
        self.box = estimate
        self.misses = 0
        self.points = self.features(gray)
        return estimate


class TeamTrack:
    def __init__(self, frame, gray, box, field, contour=None, nano_params=None):
        self.tracker = RobotTrack(gray, box, contour)
        self.recovery = AppearanceRecovery(frame, box, field)
        self.identity = Identity(frame, box)
        self.classify = None
        self.pending = None
        self.since_verified = 0
        self.agreements = 0
        self.supported = box
        self.unvalidated = 0
        self.identity_frames = 0
        self.recovery_frames = 0
        self.nano_params = nano_params
        self.nano = None
        self.nano_reference = box
        self.reset_nano(frame, box)

    def reset_nano(self, frame, box):
        if self.nano_params is None:
            return
        h, w = frame.shape[:2]
        x, y, right, bottom = rect(box, w, h)
        try:
            self.nano = cv.TrackerNano_create(self.nano_params)
            self.nano.init(frame, (int(x), int(y), int(right - x), int(bottom - y)))
            self.nano_reference = box
        except cv.error:
            self.nano = None

    def reidentify(self, frame, gray, robot, detections):
        """Follow the seeded robot through robot detections by position, then appearance.

        The detection overlapping or nearest the last confirmed box continues
        the track; robots move little between samples. The search widens while
        the robot is unseen, so a signal dropout resumes where the robot was.
        Appearance only separates nearby robots, or re-finds one lost for
        several seconds. Signatures that still resemble the seed teach the gallery.
        """
        prior = self.supported
        side = max(prior[2] - prior[0], prior[3] - prior[1])
        area = (prior[2] - prior[0]) * (prior[3] - prior[1])
        lost = self.since_verified > 30
        reach = side * (.6 + .15 * min(self.since_verified, 20))

        def plausible(box):
            ratio = (box[2] - box[0]) * (box[3] - box[1]) / max(area, 1e-6)
            return .4 <= ratio <= 2.2 and (iou(box, prior) > .25 or np.linalg.norm(center(box) - center(prior)) < reach)

        if self.classify is not None:
            return self.recognize(frame, gray, robot, detections, plausible)
        candidates = detections if lost else [box for box in detections if plausible(box)]
        if not candidates:
            return robot, False
        if lost:
            best, _ = self.identity.choose(frame, candidates, minimum=.62)
            if best is None:
                return robot, False
        elif len(candidates) == 1:
            best = candidates[0]
        else:
            gallery = self.identity.gallery
            scored = sorted(((iou(box, prior) + similarity(gallery, signature(frame, box))
                              - .3 * np.linalg.norm(center(box) - center(prior)) / max(reach, 1e-6), index)
                             for index, box in enumerate(candidates)), reverse=True)
            if scored[0][0] - scored[1][0] < .08:
                held = [box for box in candidates if robot is not None and iou(box, robot) > .40]
                if len(held) != 1:
                    return robot, False
                best = held[0]
            else:
                best = candidates[scored[0][1]]
        if self.agreements % 10 == 0 and similarity([self.identity.seed], signature(frame, best)) >= .5:
            self.identity.confirm(frame, best)
        return self.follow(gray, frame, robot, best)

    def follow(self, gray, frame, robot, best):
        if robot is None or iou(best, robot) < .40:
            self.tracker = RobotTrack(gray, best)
            self.reset_nano(frame, best)
            self.recovery_frames += robot is None
        self.agreements += 1
        self.since_verified = 0
        return best, True

    def recognize(self, frame, gray, robot, detections, plausible):
        """Follow the team's robot using its trained identity classifier.

        A confident, clearly separated team detection near the track is taken
        at once; a distant one must persist for three samples. Otherwise nearby
        detections are ranked by overlap and team probability, and a robot that
        the classifier rules out is never followed.
        """
        probability = self.classify(frame, detections)
        order = np.argsort(probability)[::-1]
        top = probability[order[0]]
        runner = probability[order[1]] if len(order) > 1 else 0.
        if top >= .7 and top - runner >= .3:
            best = detections[order[0]]
            if plausible(best) or self.since_verified > 30:
                self.pending = None
                return self.follow(gray, frame, robot, best)
            same = self.pending is not None and np.linalg.norm(center(best) - center(self.pending[0])) < .05
            self.pending = (best, self.pending[1] + 1 if same else 1)
            if self.pending[1] >= 3:
                self.pending = None
                return self.follow(gray, frame, robot, best)
        nearby = [(iou(box, self.supported) + 1.5 * p, index) for index, (box, p) in enumerate(zip(detections, probability))
                  if plausible(box) and p >= .05]
        if not nearby:
            return robot, False
        nearby.sort(reverse=True)
        if len(nearby) > 1 and nearby[0][0] - nearby[1][0] < .2:
            return robot, False
        return self.follow(gray, frame, robot, detections[nearby[0][1]])

    def nano_box(self, frame):
        if self.nano is None:
            return None
        ok, (x, y, width, height) = self.nano.update(frame)
        if not ok or self.nano.getTrackingScore() < .68:
            return None
        h, w = frame.shape[:2]
        box = np.clip(np.array((x, y, x + width, y + height)) / (w, h, w, h), 0, 1)
        size = box[2:] - box[:2]
        reference = self.nano_reference[2:] - self.nano_reference[:2]
        prior = self.supported
        if np.any(size < .38 * reference) or np.any(size > 1.95 * reference) or np.linalg.norm(
            (center(box) - center(prior)) / np.maximum(prior[2:] - prior[:2], .001)
        ) > .88:
            return None
        return box

    def advance(self, frame, gray, generic, named, moving_camera, transform, anchor=None):
        if anchor is not None:
            self.tracker = RobotTrack(gray, anchor)
            self.supported, self.unvalidated, self.since_verified = anchor, 0, 0
            self.recovery.find(frame, anchor, background_transform=transform)
            self.reset_nano(frame, anchor)
            return anchor
        robot = self.tracker.advance(gray, generic)
        self.since_verified += 1
        if generic and not named:
            robot, verified = self.reidentify(frame, gray, robot, generic)
            if verified:
                self.supported, self.unvalidated = robot, 0
                return robot
        if named:
            best, confidence = max(named, key=lambda candidate: candidate[1])
            agrees = robot is not None and iou(robot, best) > .30
            if confidence >= .48 or confidence >= .30 and agrees:
                self.identity_frames += 1
                self.supported, self.unvalidated = best, 0
                if not agrees or iou(self.tracker.box, best) < .62:
                    self.tracker = RobotTrack(gray, best)
                    self.reset_nano(frame, best)
                return best
        nano = self.nano_box(frame)
        if nano is not None:
            self.supported, self.unvalidated = nano, 0
            # Keep the feature track close without rebuilding its template
            # on a different robot after an occlusion.
            if robot is None or iou(robot, nano) < .45:
                self.tracker = RobotTrack(gray, nano)
            return nano
        broad = robot is None or self.unvalidated > 5
        appearance = self.recovery.find(frame, self.supported if broad or moving_camera else robot,
                                        lost=broad, background_transform=transform)
        if appearance is not None:
            overlaps = robot is not None and iou(robot, appearance) > .28
            if overlaps or broad:
                self.supported, self.unvalidated = appearance, 0
                if not overlaps:
                    self.tracker = RobotTrack(gray, appearance)
                    self.recovery_frames += 1
                    self.reset_nano(frame, appearance)
                    return appearance
                return robot
        self.unvalidated += 1
        if self.nano_params is not None and self.unvalidated > 3:
            return None
        return None if moving_camera and self.recovery.hue is not None and self.unvalidated > 12 else robot


def color_detections(frame):
    """Geometry-gated HSV proposals supplement a generic sports-ball detector."""
    h, w = frame.shape[:2]
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    minimum = max(5, round(h * .009) ** 2)
    maximum = (h * .073) ** 2
    found = []
    for kind, hues in BALL_HUES.items():
        mask = np.zeros((h, w), np.uint8)
        for lo, hi in hues:
            mask |= cv.inRange(hsv, (lo, 105, 85), (hi, 255, 255))
        contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv.contourArea(contour)
            if not minimum <= area <= maximum:
                continue
            x, y, bw, bh = cv.boundingRect(contour)
            perimeter = cv.arcLength(contour, True)
            roundness = 4 * math.pi * area / max(1, perimeter * perimeter)
            if min(bw, bh) < 4 or not .62 <= bw / bh <= 1.62 or roundness < .60:
                continue
            found.append((kind, np.array((x, y, x + bw, y + bh)) / (w, h, w, h), .43))
    return found


@dataclass
class BallTrack:
    id: int
    kind: str
    samples: list = field(default_factory=list)
    release: float | None = None
    release_team: str | None = None
    arrivals: dict = field(default_factory=dict)
    flower_visit: FlowerVisit | None = None
    flower_volumes: dict = field(default_factory=dict)

    def update(self, now, box, robot, zones, flowers, primary):
        point = center(box)
        if isinstance(robot, dict):
            nearby = [team for team, target in robot.items() if target is not None and inside(point, target, .015)]
            close = nearby[0] if len(nearby) == 1 else None
            clear = not nearby
        else:
            close = robot is not None and inside(point, robot, .025)
            clear = not close
        if clear and self.release is None and self.samples:
            recent = [sample for sample in self.samples[-12:] if now - sample[0] <= .8 and sample[2]]
            unique = {sample[2] for sample in recent}
            if len(recent) >= (2 if isinstance(robot, dict) else 1) and len(unique) == 1 and np.linalg.norm(
                point - center(recent[-1][1])
            ) > .025:
                self.release = now
                if isinstance(robot, dict):
                    self.release_team = recent[-1][2]
        if flowers:
            observe_flower(self, now, box, flowers, primary)
        self.samples.append((now, box, close))
        for index, zone in enumerate(zones):
            if zone.kind == "flower":
                continue
            if not inside(point, zone.box):
                self.arrivals.pop(index, None)
            elif index not in self.arrivals:
                self.arrivals[index] = now

    def forecast(self, now):
        time, box, _ = self.samples[-1]
        point = center(box)
        if len(self.samples) > 1:
            prev_t, prev_box, _ = self.samples[-2]
            delta = (point - center(prev_box)) / max(.01, time - prev_t)
            point += np.clip(delta * (now - time), -.1, .1)
        return point


def match_tracks(tracks, observations, time, robot, zones, primary):
    active = [track for track in tracks if time - track.samples[-1][0] <= .60]
    flowers = {index: zone.box for index, zone in enumerate(zones) if zone.kind == "flower"}
    matched = set()
    if active and observations:
        flower_hits = [flower_at(box, flowers) for _, box, _ in observations] if flowers else []
        cost = np.full((len(active), len(observations)), 10.0)
        for i, track in enumerate(active):
            expected = track.forecast(time)
            visit = track.flower_visit
            for j, (kind, box, _) in enumerate(observations):
                if track.kind == kind:
                    point = center(box)
                    if visit is not None and flower_hits[j] is not None:
                        if visit.zone != flower_hits[j]:
                            continue
                        if time - visit.entered >= .25:
                            local_distance = np.linalg.norm(center(track.samples[-1][1]) - point)
                            if local_distance <= max(.009, .8 * max(box[2] - box[0], box[3] - box[1])):
                                cost[i, j] = local_distance
                            continue
                    cost[i, j] = np.linalg.norm(expected - point)
        for i, j in zip(*linear_sum_assignment(cost)):
            if cost[i, j] <= .085:
                active[i].update(time, observations[j][1], robot, zones, flowers, primary)
                matched.add(j)
    for j, (kind, box, _) in enumerate(observations):
        if j not in matched:
            track = BallTrack(len(tracks) + 1, kind)
            track.update(time, box, robot, zones, flowers, primary)
            tracks.append(track)


def early_nectar(tracks, now, zones, config, flagged):
    if config.start_time is None or not any(zone.kind == "flower" for zone in zones):
        return []
    return [row for track in tracks if (row := early_flower_nectar(track, now, config.start_time, flagged)) is not None]


def connected_launch(track, launches, entered, used):
    """Match a retained piece to a single flight with overlapping observations."""
    samples = np.array([(time, *center(box)) for time, box, _ in track.samples if entered - 1.4 <= time <= entered + .35])
    if len(samples) < 2:
        return None
    matches = []
    for i, launch in enumerate(launches):
        if i in used or launch["kind"] != track.kind or not 0 <= entered - launch["time"] <= 1.5:
            continue
        path = np.asarray(launch["flight"])
        gap = np.abs(samples[:, None, 0] - path[None, :, 0])
        distance = np.linalg.norm(samples[:, None, 1:] - path[None, :, 1:], axis=2)
        close = (gap <= .072) & (distance <= .017)
        if np.count_nonzero(np.any(close, axis=1)) >= 2 and np.count_nonzero(np.any(close, axis=0)) >= 2:
            matches.append((i, launch))
    return matches[0] if len(matches) == 1 else None


def nectar_pickups(tracks, frames, shape, transforms, config):
    """Find loose Nectar that then moves with the selected robot."""
    frame_index = {round(frame["time"], 3): index for index, frame in enumerate(frames)}
    scale = np.array(shape)
    events = []
    for track in tracks:
        if track.kind == "pollen":
            continue
        loose, held = [], []
        for time, box, _ in track.samples:
            index = frame_index.get(round(time, 3))
            robot = frames[index]["robot"] if index is not None else None
            if robot is None:
                loose.clear()
                held.clear()
                continue
            robot = np.asarray(robot)
            point = center(box)
            other_boxes = frames[index].get("robots", {})
            if any(team != config.team and other is not None and inside(point, other, .006)
                   for team, other in other_boxes.items()):
                loose.clear()
                held.clear()
                continue
            relative = (point - robot[:2]) / np.maximum(robot[2:] - robot[:2], .001)
            positions = np.stack((point, center(robot))) * scale
            if transforms:
                transform = transforms[index]
                positions = positions @ transform[:, :2].T + transform[:, 2]
            position, robot_position = positions / max(shape)
            if np.any(relative < .02) or np.any(relative > .98):
                if held:
                    loose.clear()
                    held.clear()
                if not inside(point, robot, .006):
                    loose = [entry for entry in loose if time - entry[0] <= .40]
                    loose.append((time, position))
                continue
            if len(loose) < 2 or held and time - held[-1][0] > .21:
                held.clear()
                continue
            if not held and (time - loose[-1][0] > .28 or np.linalg.norm(loose[0][1] - loose[-1][1]) > .028):
                loose.clear()
                continue
            held.append((time, position, robot_position, relative))
            first = held[0]
            if time - first[0] > 1.2:
                held.clear()
                loose.clear()
                continue
            if len(held) < 4 or time - first[0] < .27:
                continue
            movement = robot_position - first[2]
            if (np.linalg.norm(movement) < .021 or np.linalg.norm(position - first[1] - movement) > .013
                    or max(np.linalg.norm(entry[3] - first[3]) for entry in held) > .35):
                continue
            when = first[0]
            held.clear()
            loose.clear()
            if config.start_time is not None and when < config.start_time:
                continue
            opponent = track.kind != f"{config.alliance}_nectar"
            detail = "A previously loose piece entered the robot outline and moved with it. Verify the intake and the piece color."
            events.append(event("nectar_pickup", when, f"Possible {'opponent' if opponent else 'own'} Nectar pickup",
                                "G408" if opponent else "", source="vision", piece=track.kind, evidence=detail))
            if opponent:
                events.append(event("penalty", when, "Possible opponent Nectar control", "G408",
                                    severity="warning", source="vision",
                                    evidence="Verify that the robot controlled this opponent-colored piece during play. G408 calls for a warning and can carry a yellow card for strategic control."))
    return events


def hive_angle(gray, zone):
    h, w = gray.shape
    x0, y0, x1, y1 = rect(zone.box, w, h)
    crop = gray[y0:y1, x0:x1]
    if min(crop.shape) < 12:
        return 0
    edges = cv.Canny(crop, 55, 150)
    length = max(12, int(crop.shape[1] * .28))
    lines = cv.HoughLinesP(edges, 1, np.pi / 180, max(12, length // 2),
                          minLineLength=length, maxLineGap=6)
    evidence = 0
    if lines is not None:
        for x, y, a, b in lines.reshape(-1, 4):
            dx, dy = int(a) - int(x), int(b) - int(y)
            if dx and .18 < abs(dy / dx) < 1.6:
                evidence += abs(dx) * np.sign(dx * dy)
    return int(np.sign(evidence))


def hive_color(frame, zone):
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = rect(zone.box, w, h)
    hsv = cv.cvtColor(frame[y0:y1, x0:x1], cv.COLOR_BGR2HSV)
    if zone.alliance == "red":
        mask = cv.inRange(hsv, (0, 75, 45), (12, 255, 255))
        mask |= cv.inRange(hsv, (168, 75, 45), (179, 255, 255))
    else:
        mask = cv.inRange(hsv, (91, 75, 45), (134, 255, 255))
    return cv.GaussianBlur(mask.astype(np.float32) / 255, (7, 7), 1.5)


def hive_reference(cap, fps, shape, zone, registration=None):
    samples = []
    for time in zone.state_frames:
        cap.set(cv.CAP_PROP_POS_FRAMES, round(time * fps))
        ok, frame = cap.read()
        if not ok:
            return None
        frame = cv.resize(frame, shape)
        if registration is not None:
            frame = registration.stabilize(frame, reference_sample=True)
            if frame is None:
                return None
        samples.append(hive_color(frame, zone))
    difference = samples[0] - samples[1]
    weight = np.abs(difference)
    separation = float(np.sum(difference * difference))
    return (*samples, weight, separation) if separation >= 8 else None


def hive_pose(frame, zone, reference):
    first, second, weight, separation = reference
    state = hive_color(frame, zone)
    distance = float(np.sum(weight * (np.abs(state - second) - np.abs(state - first))))
    if abs(distance) < .22 * separation:
        return 0
    return 1 if distance > 0 else -1


def analyze(video: Path, config, progress, launch_video: Path | None = None, hive_weights: Path | None = None):
    import torch
    from ultralytics import SAM, YOLO

    progress(.015, "Opening the match video")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    weights = MODELS / ({"generic": "yolo26n.pt", "synthetic": "synthetic.pt", "ftc": "ftc.pt"}[config.model])
    warnings = []
    cap = cv.VideoCapture(str(video))
    try:
        fps = cap.get(cv.CAP_PROP_FPS)
        total = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or fps <= 0 or total <= 0:
            raise ValueError("OpenCV could not read the normalized video.")
        effective = {}
        manual_zones = [zone for zone in config.zones if not zone.automatic]
        marked_cells = {zone.alliance for zone in manual_zones if zone.kind == "cell"}
        if config.auto_zones and len(marked_cells) < 2 and len(manual_zones) < 32:
            progress(.016, "Finding scoring zones")
            found = detect_field(cap, fps, config, (total - 1) / fps)
            if found is not None:
                from .main import Zone

                proposals, end_time = found
                if end_time is not None and end_time <= max(seed.seed_time for seed in (config, *config.robots)) + .1:
                    end_time = config.end_time
                detected = [Zone(**zone) for zone in proposals if zone["alliance"] not in marked_cells]
                zones = (manual_zones + detected)[:32]
                config = config.model_copy(update={"zones": zones, "end_time": end_time})
                effective = {"zones": [zone.model_dump() for zone in zones], "end_time": end_time}
                warnings.append("Robo Scout detected visible Hive Cell zones. Review the boundaries and mark any visible Flowers or Gardens you want to score.")
        roster = {seed.team: seed for seed in (config, *config.robots)}
        multi = bool(config.robots)
        nano_params = None
        backbone, head = (MODELS / f"nanotrack_{part}_sim.onnx" for part in ("backbone", "head"))
        if multi and hasattr(cv, "TrackerNano_create") and backbone.is_file() and head.is_file():
            cv.setNumThreads(2)
            nano_params = cv.TrackerNano_Params()
            nano_params.backbone, nano_params.neckhead = str(backbone), str(head)
        refine = bool(nano_params is not None and config.anchors and not config.camera_motion)
        start = round(min(seed.seed_time for seed in roster.values()) * fps)
        stop = min(total - 1, round(config.end_time * fps)) if config.end_time is not None else total - 1
        cap.set(cv.CAP_PROP_POS_FRAMES, start)
        ok, first = cap.read()
        if not ok or stop <= start:
            raise ValueError("Choose an earlier robot frame and an end time after it.")
        height, width = first.shape[:2]
        field = config.field or (0, 0, 1, 1)
        extent = max(width * (field[2] - field[0]), height * (field[3] - field[1]))
        scale = min(1, 960 / extent, 1500 / max(width, height))
        shape = (round(width * scale), round(height * scale))
        native_first = first
        first = cv.resize(first, shape)
        registration = CameraRegistration(first, config.field) if config.camera_motion else None
        progress(.02, "Segmenting the selected robot" if config.sam else "Loading the detector")
        contour = None
        if config.sam and start == round(config.seed_time * fps):
            if not (MODELS / "sam2.1_t.pt").is_file():
                warnings.append("SAM weights unavailable. The tracker used the selected rectangle.")
            else:
                segmenter = None
                try:
                    segmenter = SAM(MODELS / "sam2.1_t.pt")
                    prompt = [rect(config.robot, *shape).tolist()]
                    # CPU keeps this one-shot operation independent of MPS attention kernels.
                    prediction = segmenter.predict(first, bboxes=prompt, device="cpu", imgsz=640, verbose=False)[0]
                    if prediction.masks is not None and len(prediction.masks.xyn):
                        outline = prediction.masks.xyn[0]
                        if len(outline) >= 4:
                            contour = cv.approxPolyDP(outline.astype(np.float32), .003, True).reshape(-1, 2).tolist()
                    if contour is None:
                        warnings.append("SAM did not find a usable outline. The tracker used the selected rectangle.")
                except (RuntimeError, ValueError, cv.error) as exc:
                    warnings.append(f"SAM outline unavailable ({type(exc).__name__}). The tracker used the selected rectangle.")
                finally:
                    del segmenter
        if config.model == "synthetic":
            warnings.append("This detector was fine-tuned on synthetic footage. Match accuracy is unmeasured.")
        if config.end_time is None:
            warnings.append("Match end was unset. Final ball candidates were skipped.")
        if config.start_time is None:
            warnings.append("Match start was unset. Early Nectar candidates were skipped.")
        elif config.seed_time > config.start_time + .5:
            warnings.append("The robot was marked after match start. Actions before the marked frame were skipped.")
        if not config.zones:
            warnings.append("No scoring zones were drawn. Add events in review or rerun with calibration.")
        progress(.04, "Loading YOLO weights")
        model = YOLO(weights)
        robot_model = None
        robot_weights = MODELS / "robot.pt"
        if robot_weights.is_file() and "robot" not in model.names.values():
            try:
                robot_model = YOLO(robot_weights)
            except (OSError, RuntimeError, TypeError, ValueError):
                warnings.append("Robot detector unavailable. Tracking used motion and appearance only.")
        identities = {}
        plates = None
        if robot_model is not None:
            for team in [config.team, *(seed.team for seed in config.robots)]:
                identity_weights = MODELS / f"identity-{team.strip()}.pt"
                shared = MODELS / "identity.pt"
                try:
                    if identity_weights.is_file():
                        identities[team] = TeamClassifier(identity_weights, device)
                    elif shared.is_file():
                        # With one marked robot there is no roster to compare against: a roster of
                        # just this team would score every robot 100% this team.
                        identities[team] = TeamClassifier(shared, device, team.strip(),
                                                          [t.strip() for t in roster] if len(roster) > 1 else ())
                except StopIteration:
                    pass  # The shared model has not seen this team.
                except (OSError, RuntimeError, TypeError, ValueError):
                    warnings.append(f"Identity model for {team} unavailable. Tracking used position and appearance.")
        if robot_model is not None and roster:
            plates = PlateReader(list(roster), every=max(1, round(config.sample_fps)) if multi else 5)
            if not plates.available:
                plates = None
                warnings.append("Tesseract is unavailable. Robot tracks were not anchored to team plates.")
        flower_model = None
        flower_weights = MODELS / "flower-crop.pt"
        if flower_weights.is_file() and any(zone.kind == "flower" for zone in config.zones):
            try:
                flower_model = YOLO(flower_weights)
            except (OSError, RuntimeError, TypeError, ValueError):
                warnings.append("Flower model unavailable. Used color and geometry tracking.")
        target_classes = {f"robot_{team.strip()}": team for team in roster}
        has_identity_model = f"robot_{config.team.strip()}" in model.names.values()
        identity_teams = [name.removeprefix("robot_") for name in model.names.values() if name.startswith("robot_")]
        if identity_teams and not has_identity_model:
            warnings.append(f"Identity classes cover teams {', '.join(identity_teams)}. This run used the selected robot's visual track.")
        step = max(1, round(fps / config.sample_fps))
        locked_every = max(1, round(config.sample_fps / 10))
        sample_at = lambda time: start + round((time * fps - start) / step) * step
        seeds = {team: sample_at(seed.seed_time) for team, seed in roster.items()}
        anchors = {(sample_at(anchor.time), anchor.team): np.array(anchor.box) for anchor in config.anchors
                   if anchor.team in roster and anchor.time > roster[anchor.team].seed_time}
        x0, y0, x1, y1 = rect(field, *shape)
        detection_origin = np.array((x0, y0, x0, y0))
        detection_scale = np.array((x1 - x0, y1 - y0, x1 - x0, y1 - y0))
        frame_scale = np.array((*shape, *shape))
        references = {}
        for zi, zone in enumerate(config.zones):
            if zone.kind == "hive" and zone.state_frames is not None:
                reference = hive_reference(cap, fps, shape, zone, registration)
                if reference is not None:
                    references[zi] = reference
                else:
                    warnings.append("A Hive reference could not be aligned. Verify its estimated flips in the footage.")
        if any(zone.state_frames is not None for zone in config.zones):
            cap.set(cv.CAP_PROP_POS_FRAMES, start + 1)
        tracks, frames, flips, transforms = [], [], [], []
        hive_states = {}
        events = []
        flagged = set()
        trackers = {}
        for index in range(start, stop + 1):
            if index == start:
                native_frame = native_first
                frame = first
            else:
                if not cap.grab():
                    break
                if (index - start) % step:
                    continue
                ok, native_frame = cap.retrieve()
                if not ok:
                    break
                frame = cv.resize(native_frame, shape)
            now = index / fps
            gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            if registration is not None and len(frames) % 3 == 0:
                registration.update(frame)
            background_transform = registration.transform if registration is not None else None
            zones = registration.boxes(config.zones) if registration is not None else config.zones
            field_image = frame[y0:y1, x0:x1]
            proposals = [(kind, (box * detection_scale + detection_origin) / frame_scale, score)
                         for kind, box, score in color_detections(field_image)]
            prediction = model.predict(field_image, imgsz=960 if config.model == "ftc" else 768 if config.camera_motion else 640,
                                       conf=.17, max_det=100, device=device, verbose=False)[0]
            observed, robots, targets = [], [], {team: [] for team in roster}
            if robot_model is not None:
                found = robot_model.predict(field_image, imgsz=640, conf=.35, max_det=12, device=device, verbose=False)[0]
                robots.extend(np.clip((np.array(coords) + detection_origin) / frame_scale, 0, 1)
                              for *coords, _, _ in found.boxes.data.cpu().numpy())
            for *coords, score, cls in prediction.boxes.data.cpu().numpy():
                kind = prediction.names[int(cls)]
                box = np.clip((np.array(coords) + detection_origin) / frame_scale, 0, 1)
                if kind in target_classes:
                    targets[target_classes[kind]].append((box, float(score)))
                elif kind == "robot":
                    robots.append(box)
                elif kind in BALLS:
                    observed.append((kind, box, float(score)))
                elif kind == "sports ball":
                    overlaps = [candidate for candidate in proposals if inside(center(candidate[1]), box, .012)]
                    if overlaps:
                        kind, tight, _ = max(overlaps, key=lambda candidate: iou(box, candidate[1]))
                        observed.append((kind, tight, float(score)))
            for proposal in proposals:
                if not any(np.linalg.norm(center(proposal[1]) - center(found[1])) < .012 for found in observed):
                    observed.append(proposal)
            flower_proposals = flower_detections(frame, zones)
            if flower_model is not None:
                try:
                    flower_proposals.extend(trained_flower_detections(native_frame, zones, flower_model, device))
                except (OSError, RuntimeError, ValueError, cv.error):
                    flower_model = None
                    warnings.append("Flower model stopped. Continued with color and geometry tracking.")
            if flower_proposals:
                observed = merge_flower_detections(observed, flower_proposals)
            boxes, prior = {}, {}
            for team, seed in roster.items():
                if index == seeds[team]:
                    box = np.array(seed.robot)
                    if multi:
                        trackers[team] = TeamTrack(frame, gray, box, config.field,
                                                   contour if team == config.team else None, nano_params)
                        trackers[team].classify = identities.get(team)
                    else:
                        # One marked robot: a fixed-size box that never adopts merged detections.
                        trackers[team] = LockedTrack(frame, box, identities.get(team))
                    boxes[team] = box
                elif team in trackers and not multi:
                    anchor = anchors.get((index, team))
                    # The fixed-size tracker was tuned at 10 updates per second; between updates the box holds.
                    if anchor is None and (index - seeds[team]) % (step * locked_every):
                        boxes[team] = trackers[team].box
                        continue
                    vetoes = []
                    if anchor is None and plates is not None and robots:
                        anchor = plates.check(native_frame, robots, now).get(team)
                        plates.anchors += anchor is not None
                        vetoes = plates.vetoes
                        if anchor is not None and team in plates.points:
                            anchor = plates.points[team]
                    boxes[team] = trackers[team].step(frame, robots, anchor, vetoes)
                elif team in trackers:
                    tracking = trackers[team]
                    if multi:
                        prior[team] = (copy(tracking.tracker), tracking.supported)
                    boxes[team] = tracking.advance(frame, gray, robots, targets[team], config.camera_motion,
                                                   background_transform, anchors.get((index, team)))
                else:
                    boxes[team] = None
            if multi:
                collisions = {team for team, box in boxes.items() if box is not None and any(
                    other != team and other_box is not None and iou(box, other_box) > .50
                    for other, other_box in boxes.items()
                )}
                for team in collisions:
                    if team in prior and (index, team) not in anchors:
                        trackers[team].tracker, trackers[team].supported = prior[team]
                        boxes[team] = None
            # The plate snaps a track back to its robot; with one marked robot this stops it drifting to others.
            if multi and plates is not None and robots and not any((index, team) in anchors for team in roster):
                for team, box in plates.check(native_frame, robots, now).items():
                    if boxes.get(team) is not None and iou(boxes[team], box) > .45:
                        continue
                    # The plate says this robot is `team`: move that track here and
                    # clear any other track that was following this robot.
                    for other, other_box in boxes.items():
                        if other != team and other_box is not None and iou(other_box, box) > .45:
                            boxes[other] = None
                            # Unknown beats wrong: that team resumes when its own plate is read.
                            trackers.pop(other, None)
                    classify = trackers[team].classify if team in trackers else identities.get(team)
                    trackers[team] = TeamTrack(frame, gray, box, config.field, None, nano_params)
                    trackers[team].classify = classify
                    boxes[team] = box
                    plates.anchors += 1
            robot = boxes[config.team]
            if not refine:
                match_tracks(tracks, observed, now, boxes if multi else robot, zones, config.team)
                events.extend(early_nectar(tracks, now, zones, config, flagged))
            reference_frame = registration.stabilize(frame) if registration is not None else frame
            reference_gray = cv.cvtColor(reference_frame, cv.COLOR_BGR2GRAY) if registration is not None else gray
            for zi, zone in enumerate(config.zones):
                if zone.kind == "hive":
                    reference = references.get(zi)
                    angle = hive_pose(reference_frame, zone, reference) if reference is not None else hive_angle(reference_gray, zone)
                    stable, last, streak = hive_states.get(zi, (0, 0, 0))
                    streak = streak + 1 if angle and angle == last else int(bool(angle))
                    hold = .45 if reference is not None else .24
                    if streak >= max(2, round(config.sample_fps * hold)) and angle != stable:
                        if stable:
                            flips.append((now, zi))
                        stable = angle
                    hive_states[zi] = stable, angle, streak
            frames.append({"time": round(now, 3), "robot": robot.round(4).tolist() if robot is not None else None,
                           # Other robots the detector saw, so a shot can be credited to the nearest robot.
                           **({} if multi else {"others": [np.round(box, 4).tolist() for box in robots
                                                           if robot is None or not inside(center(robot), box)]}),
                           "mask": np.round(trackers[config.team].tracker.contour, 4).tolist() if robot is not None and multi and trackers[config.team].tracker.contour is not None else None,
                           **({"robots": {team: box.round(4).tolist() if box is not None else None
                                          for team, box in boxes.items()},
                               "reanchored": [team for team in roster if (index, team) in anchors]} if multi else {}),
                           **({"zones": [np.round(zone.box, 4).tolist() for zone in zones]} if registration is not None else {}),
                           "balls": [{"class": k, "box": b.round(4).tolist(), "confidence": round(c, 2)}
                                     for k, b, c in observed[:65]]})
            if registration is not None:
                transforms.append(registration.transform)
            if len(frames) % max(1, config.sample_fps) == 0:
                progress(.05 + (.50 if refine else .67 if config.scan_shots else .90) * (index - start) / (stop - start),
                         "Tracking the robot and game pieces")
        if not frames:
            raise ValueError("The selected interval has no readable video frames.")
        if refine:
            cap.release()
            progress(.56, "Checking team tracks against keyframes")
            try:
                refine_roster(video, frames, roster, config.anchors, shape, nano_params, field,
                              lambda value: progress(.56 + .15 * value, "Checking team tracks against keyframes"))
            except cv.error:
                warnings.append("Bidirectional tracking was unavailable. Using the forward tracks.")
            for frame in frames:
                observations = [(ball["class"], np.asarray(ball["box"]), ball["confidence"]) for ball in frame["balls"]]
                match_tracks(tracks, observations, frame["time"], frame["robots"], config.zones, config.team)
                events.extend(early_nectar(tracks, frame["time"], config.zones, config, flagged))
        final_time = frames[-1]["time"]
        if multi:
            for team, seed in roster.items():
                team_frames = [{**frame, "robot": frame["robots"][team]} for frame in frames]
                events.extend({**row, "team": team} for row in nectar_pickups(
                    tracks, team_frames, shape, transforms, config.model_copy(update={"team": team, "alliance": seed.alliance})))
        else:
            events.extend(nectar_pickups(tracks, frames, shape, transforms, config))
        launches = []
        cells = {}
        if config.scan_shots and not config.camera_motion:
            for alliance in ("red", "blue"):
                marked = [zone.box for zone in config.zones if zone.kind == "cell" and zone.alliance == alliance]
                # A Hive has two Cells and each TIP swaps which one faces up, so
                # both marked Cell positions are watched for entries.
                for number, box in enumerate(marked[:2]):
                    cells[alliance if number == 0 else f"{alliance}:{number + 1}"] = box
        if config.scan_shots:
            from .launches import scan_launches

            cap.release()
            progress(.73, "Finding launches at video frame rate")
            launches = scan_launches(launch_video or video, frames, config,
                                    lambda value, stage: progress(.73 + (.17 if cells else .24) * value, stage))
            from .shot_model import ShotModel, likely_shot

            shot_model = ShotModel.load(MODELS / "shot-motion.json")
            if shot_model is not None:
                launches = [launch for launch in launches if likely_shot(shot_model, launch["samples"])]
            flight_weights = MODELS / "ball-flight.pt"
            if flight_weights.is_file():
                from ultralytics import YOLO

                from .ball_flights import merge, scan_flights
                from .launches import RobotBoxes, _nearest_robot

                stage = "Following balls in flight with the trained detector"
                capture = cv.VideoCapture(str(launch_video or video))
                full_w, full_h = capture.get(cv.CAP_PROP_FRAME_WIDTH), capture.get(cv.CAP_PROP_FRAME_HEIGHT)
                capture.release()
                try:
                    flights = scan_flights(launch_video or video, YOLO(flight_weights), device, frames[0]["time"],
                                           frames[-1]["time"], progress=lambda value: progress(.88 + .03 * value, stage))
                except (OSError, RuntimeError, ValueError, cv.error):
                    flights = []
                    warnings.append("The in-flight ball detector stopped. Used the color launch scan only.")
                robot_boxes = ({seed.team: RobotBoxes(frames, full_w, full_h, seed.team) for seed in roster.values()}
                               if multi else {None: RobotBoxes(frames, full_w, full_h)})
                kept = []
                for flight in flights:
                    flight["release"] = [flight["release_norm"][0] * full_w, flight["release_norm"][1] * full_h]
                    flight["velocity"] = [flight["velocity_norm"][0] * full_w, flight["velocity_norm"][1] * full_h]
                    team, ambiguous, found = _nearest_robot(flight, robot_boxes, full_h)
                    if not found:
                        continue  # another robot's shot
                    kept.append(flight)
                    flight["team"] = team
                    if ambiguous:
                        flight["ambiguous"] = ambiguous
                launches = merge(launches, kept)
            if not getattr(config, "nectar_shots", False):
                # Red and blue robot parts pass the Nectar color test; no Nectar is launched in BIOBUZZ.
                launches = [launch for launch in launches if launch["kind"] == "pollen"]
            from .launches import from_tracked_robot, same_ball

            launches = same_ball(launches)
            if not multi:
                # Trace each ball back along its arc: keep it only if it comes out of the marked robot.
                frame_times = [frame["time"] for frame in frames]

                def nearest(when):
                    index = min(max(0, int(np.searchsorted(frame_times, when))), len(frames) - 1)
                    candidates = [k for k in (index - 1, index) if 0 <= k < len(frames)]
                    k = min(candidates, key=lambda k: abs(frame_times[k] - when))
                    return frames[k] if abs(frame_times[k] - when) <= .12 else None

                ours_at = lambda when: (frame := nearest(when)) and frame.get("robot")
                others_at = lambda when: (frame := nearest(when)) and frame.get("others") or []
                launches = [launch for launch in launches
                            if from_tracked_robot(launch.get("flight") or launch["samples"], ours_at, others_at)]
            for launch in launches:
                kind = launch["kind"]
                row = event(f"{kind}_launch", launch["time"], f"Possible {kind.replace('_', ' ').title()} launch",
                            "", source="vision",
                            evidence="The fast ball pass found a rising trajectory leaving the tracked robot. Check the launch and its color.")
                row["trajectory"] = launch["samples"]
                if multi:
                    row["team"] = launch["team"]
                events.append(row)
        if cells:
            from .hive_entries import scan_mouths, shooter_below, verified_candidates

            stage = "Following Pollen into the Hive openings"
            progress(.91, stage)
            arrivals = None
            count_weights = MODELS / "cell-count.pt"
            observations = {}
            if count_weights.is_file():
                # The trained ball-count model replaces the color scan: entries are rises in the count.
                from ultralytics import YOLO

                from .hive_entries import count_arrivals, count_timeline
                try:
                    timelines = count_timeline(launch_video or video, cells, YOLO(count_weights), frames[0]["time"],
                                               frames[-1]["time"], device, rate=60,
                                               progress=lambda value: progress(.91 + .07 * value, stage))
                    arrivals = {key: count_arrivals(rows, cells[key]) for key, rows in timelines.items()}
                except (OSError, RuntimeError, ValueError, cv.error):
                    warnings.append("The Cell ball-count model stopped. Used the color scan for entries.")
            if arrivals is None:
                try:
                    observations = scan_mouths(launch_video or video, cells, hive_weights, frames[0]["time"],
                                               frames[-1]["time"], device, lambda value: progress(.91 + .07 * value, stage))
                except (OSError, RuntimeError, ValueError, cv.error):
                    warnings.append("The Hive crop scan was unavailable. Used launch paths for entry suggestions.")
            alliances = {team: seed.alliance for team, seed in roster.items()} if multi else {None: config.alliance}
            frame_times = [frame["time"] for frame in frames]

            def boxes_at(team, when):
                index = min(range(len(frames)), key=lambda k: abs(frame_times[k] - when))
                box = frames[index].get("robots", {}).get(team) if multi else frames[index].get("robot")
                return box if abs(frame_times[index] - when) < .25 else None

            for i, hit in verified_candidates(launches, cells, alliances, observations, arrivals).items():
                launch = launches[i] if isinstance(i, int) else None
                if launch is None:
                    key = i[2]
                    side = key.split(":")[0]
                    # With one marked robot, only its own alliance's Cell counts, and only while it is below the Cell.
                    below = ([t for t, a in alliances.items() if a == side] if multi
                             else ["self"] if side == config.alliance else [])
                    team = shooter_below(hit.time, cells[key], below, boxes_at)
                    if team is None and not multi:
                        continue
                    team = None if team == "self" else team
                    if team is not None or not multi:
                        # The entry proves a shot that the flight scan could not see.
                        shot = event("pollen_launch", round(max(0, hit.time - .5), 3), "Shot inferred from a Hive entry", "",
                                     source="vision", evidence="A ball came to rest in the Cell while this robot was "
                                     "below it, and no launch path was visible. Check the shot.")
                        shot["inferred"] = True
                        if multi:
                            shot["team"] = team
                        events.append(shot)
                        launch = {"time": shot["time"], "kind": "pollen", "team": team}
                piece = launch["kind"] if launch is not None else "pollen"
                row = event("cell_entry", hit.time, f"Possible {piece.replace('_', ' ').title()} Hive entry", "",
                            source="vision", piece=piece,
                            evidence="The ball came into the marked Cell and came to rest. Check the release and whether it stayed inside."
                            if launch is not None else
                            "A ball came to rest in the Cell but no launch was linked. Check who shot it.")
                if launch is not None:
                    row["launch_time"] = launch["time"]
                row["trajectory"] = hit.path
                team = launch.get("team") if launch is not None else None
                events.append({**row, "team": team} if multi and team is not None else row)
        end_cells = {}
        end_flowers = []
        used_launches = set()
        if config.end_time is not None and abs(final_time - config.end_time) <= max(.35, 2 / config.sample_fps):
            max_stale = max(.28, 1.5 / config.sample_fps)
            end_flowers, flower_events = final_flowers(tracks, config.zones, final_time, max_stale, roster)
            events.extend(flower_events)
            for track in tracks:
                if final_time - track.samples[-1][0] > max_stale or settled_in_flower(track, final_time, max_stale):
                    continue
                cell_hits = [(zi, entered) for zi, entered in track.arrivals.items()
                             if config.zones[zi].kind == "cell" and final_time - entered >= .4]
                if cell_hits:
                    cell = config.zones[min(cell_hits, key=lambda hit: hit[1])[0]].alliance
                    visible = end_cells.setdefault(cell, {"pollen": 0, "nectar": 0})
                    visible["pollen" if track.kind == "pollen" else "nectar"] += 1
                if track.release is None and not (multi and launches):
                    continue
                possible = [(zi, entered) for zi, entered in track.arrivals.items() if
                            config.zones[zi].kind in FINAL_ZONES and (track.release is None or entered >= track.release) and
                            final_time - entered >= .4]
                if not possible:
                    continue
                # Each physical track can contribute at most one final ball.
                zi, entered = min(possible, key=lambda hit: ((config.zones[hit[0]].box[2] - config.zones[hit[0]].box[0]) *
                                                      (config.zones[hit[0]].box[3] - config.zones[hit[0]].box[1])))
                zone = config.zones[zi]
                team = track.release_team if multi else config.team
                link = connected_launch(track, launches, entered, used_launches) if multi and zone.kind == "cell" else None
                if link:
                    launch_index, launch = link
                    if team is not None and team != launch["team"]:
                        continue
                    team = launch["team"]
                elif track.release is None:
                    continue
                if team not in roster or zone.alliance != roster[team].alliance:
                    continue
                if zone.kind == "cell" and any(
                    track.arrivals[zi] < when - .6 and iou(zone.box, config.zones[hive_index].box) > 0
                    for when, hive_index in flips
                ):
                    continue
                kind, rule = FINAL_ZONES[zone.kind]
                detail = {"cell": "Check that this was the upward-facing Cell after settling.",
                          "garden": "Check that the ball overlaps the alliance Garden."}[zone.kind]
                row = event(kind, final_time, f"Possible final {track.kind.replace('_', ' ').title()} in {zone.kind.title()}",
                            rule, source="vision", piece=track.kind,
                            evidence=f"The ball track moved away from the selected robot and remained in the marked zone. {detail}")
                if link:
                    used_launches.add(launch_index)
                    row["evidence"] = f"The flight at {launch['time']:.2f}s matches the retained piece’s path. {detail}"
                    row["launch_time"] = launch["time"]
                events.append({**row, "team": team} if multi else row)
        coverage = sum(frame["robot"] is not None for frame in frames) / len(frames)
        if coverage < .85:
            warnings.append(f"Robot visible in {coverage:.0%} of sampled frames. Review gaps for missed events.")
        return {"events": sorted(events, key=lambda row: row["time"]), "frames": frames,
                "coverage": round(coverage, 3), "mode": config.model, "device": device,
                "segmentation": contour is not None, "identity_model": has_identity_model,
                "identity_detections": sum(track.identity_frames for track in trackers.values()),
                "plate_reads": plates.reads if plates is not None else None,
                "plate_anchors": plates.anchors if plates is not None else None,
                "appearance_recoveries": sum(track.recovery_frames for track in trackers.values()),
                "effective_setup": effective,
                "end_cells": end_cells,
                "end_flowers": end_flowers,
                "flower_model": flower_model is not None,
                "flower_time": final_time if end_flowers else None,
                "team_coverage": {team: round(sum(frame["robots"][team] is not None for frame in frames) / len(frames), 3)
                                  for team in roster} if multi else {},
                "shot_scan": config.scan_shots, "entry_scan": bool(cells), "pickup_scan": True, "launch_count": len(launches), "hive_changes": [
                    {"time": round(time, 3), "alliance": config.zones[zone].alliance,
                     "reference_calibrated": zone in references} for time, zone in flips],
                "warnings": warnings}
    finally:
        cap.release()
