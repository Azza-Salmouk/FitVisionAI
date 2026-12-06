import unittest
from types import SimpleNamespace

from jumping_jacks_analyzer import JumpingJacksAnalyzer


def make_pose(open_pose=False, arms_only=False):
    points = [
        SimpleNamespace(x=0.5, y=0.5, visibility=1.0)
        for _ in range(33)
    ]

    points[11] = SimpleNamespace(x=0.4, y=0.3, visibility=1.0)
    points[12] = SimpleNamespace(x=0.6, y=0.3, visibility=1.0)
    points[13] = SimpleNamespace(x=0.38, y=0.4, visibility=1.0)
    points[14] = SimpleNamespace(x=0.62, y=0.4, visibility=1.0)

    if open_pose or arms_only:
        points[15] = SimpleNamespace(x=0.3, y=0.05, visibility=1.0)
        points[16] = SimpleNamespace(x=0.7, y=0.05, visibility=1.0)
    else:
        points[15] = SimpleNamespace(x=0.4, y=0.55, visibility=1.0)
        points[16] = SimpleNamespace(x=0.6, y=0.55, visibility=1.0)

    if open_pose:
        points[27] = SimpleNamespace(x=0.25, y=0.9, visibility=1.0)
        points[28] = SimpleNamespace(x=0.75, y=0.9, visibility=1.0)
    else:
        points[27] = SimpleNamespace(x=0.46, y=0.9, visibility=1.0)
        points[28] = SimpleNamespace(x=0.54, y=0.9, visibility=1.0)

    return points


class TestJumpingJacksAnalyzer(unittest.TestCase):

    def test_correct_repetition_is_counted(self):
        analyzer = JumpingJacksAnalyzer()

        for _ in range(4):
            analyzer.analyze(make_pose(), 640, 480)

        for _ in range(4):
            analyzer.analyze(make_pose(open_pose=True), 640, 480)

        for _ in range(4):
            result = analyzer.analyze(make_pose(), 640, 480)

        self.assertEqual(result["counter"], 1)
        self.assertEqual(result["incorrect_counter"], 0)
        self.assertEqual(result["total_attempts"], 1)

    def test_incomplete_repetition_is_rejected(self):
        analyzer = JumpingJacksAnalyzer()

        for _ in range(4):
            analyzer.analyze(make_pose(), 640, 480)

        for _ in range(4):
            analyzer.analyze(make_pose(arms_only=True), 640, 480)

        for _ in range(4):
            result = analyzer.analyze(make_pose(), 640, 480)

        self.assertEqual(result["counter"], 0)
        self.assertEqual(result["incorrect_counter"], 1)
        self.assertEqual(result["total_attempts"], 1)

    def test_reset(self):
        analyzer = JumpingJacksAnalyzer()
        analyzer.counter = 5
        analyzer.reset()
        self.assertEqual(analyzer.counter, 0)
        self.assertEqual(analyzer.stage, "CLOSED")


if __name__ == "__main__":
    unittest.main(verbosity=2)
