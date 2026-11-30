import unittest

from backend.launches import from_tracked_robot


def arc(x0, y0, vx=.05, vy=-1.2, g=1.6, n=8):
    """A rising ball path starting at (x0, y0), sampled every 1/60 s after it is first seen."""
    return [[t, x0 + vx * t, y0 + vy * t + g * t * t] for t in (i / 60 for i in range(n))]


class ArcAttributionTest(unittest.TestCase):
    ours = [.40, .60, .48, .72]
    neighbor = [.50, .60, .58, .72]

    def test_shot_out_of_marked_robot_counts(self):
        # First seen 0.1 s after release, already above the robot.
        flight = arc(.44, .60 - .12)
        self.assertTrue(from_tracked_robot(flight, lambda t: self.ours, lambda t: [self.neighbor]))

    def test_neighbor_shot_beside_marked_robot_does_not_count(self):
        flight = arc(.545, .60 - .12)
        self.assertFalse(from_tracked_robot(flight, lambda t: self.ours, lambda t: [self.neighbor]))

    def test_lost_robot_gets_no_credit(self):
        self.assertFalse(from_tracked_robot(arc(.44, .48), lambda t: None, lambda t: []))


if __name__ == "__main__":
    unittest.main()
