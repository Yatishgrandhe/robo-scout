import unittest

from backend.launches import same_ball


def shot(time, team, points):
    return {"time": time, "team": team, "kind": "pollen", "samples": [[time, .5, .5]] * 2,
            "flight": [[time, .5, .5]] * points}


class SameBallTest(unittest.TestCase):
    def test_repeat_find_keeps_longer_flight(self):
        kept = same_ball([shot(8.79, "26691", 4), shot(8.82, "26691", 9)])
        self.assertEqual([row["time"] for row in kept], [8.82])

    def test_volley_shots_stay_separate(self):
        kept = same_ball([shot(8.65, "26691", 5), shot(8.75, "26691", 5), shot(9.1, "26691", 5)])
        self.assertEqual(len(kept), 3)

    def test_two_robots_at_once_both_count(self):
        self.assertEqual(len(same_ball([shot(48.76, "7974", 5), shot(48.78, "14631", 5)])), 2)


if __name__ == "__main__":
    unittest.main()
