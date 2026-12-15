"""道路と歩道の接続を、外部の地図を使わずに検査する。python tools/test_streets.py"""
import unittest

import cv2
import numpy as np

import ground
import streets
from survey import Survey
from tm3d import MeshBuilder


class StreetTest(unittest.TestCase):
    def test_ground_pixel_scale(self):
        # 横方向の縮尺で南端を計算すると、歩道と車道を 1 画素取り違える。
        cv = ground.Canvas((0, 0, 30, 40.5), 60, 80, base=ground.SIDEWALK)
        cv.mat[-2] = ground.ASPHALT
        test = ground.asphalt_test(cv)
        self.assertTrue(test(15., 0.75))
        np.testing.assert_array_equal(test(15., [0.25, 0.75, 1.25]), [False, True, False])

    def test_pedestrian_street_and_driveway(self):
        # 狸小路のように、車道を挟んで両側に歩行者道がある交差点。
        bounds = (-40, -40, 40, 40)
        sv = Survey(bounds)
        sv.polys = [[np.array(r)] for r in (
            [(-10, -40), (10, -40), (10, 40), (-10, 40)],
            [(-40, -5), (40, -5), (40, 5), (-40, 5)])]
        main = [(0, -40), (0, 40)]
        scene = dict(zones=[], rails=[], under=[], waters=[], walks=[(main, 23, 4)],
                     roads_sv=[(main, 12, ground.ASPHALT)],
                     paths_sv=[([(s * 40, 0), (s * 7, 0)], 14, ground.PATH_TOWN) for s in (-1, 1)],
                     paths=[([(25, 24), (0, 24)], 4, ground.PATH_TOWN)],
                     roads=[([(-30, -25), (0, -25)], 4, ground.PARKING)])
        for size in (180, 320):
            cv = ground.Canvas(bounds, size, size)
            ground.paint(cv, scene, survey=sv)
            road = ground.asphalt_test(cv)
            for x in (-5., 0., 5.):
                self.assertTrue(road(x, np.arange(-38, 39)).all())
            self.assertFalse(road(8., 24.))
            self.assertFalse(road(-8., -25.))
            self.assertEqual(cv.mat[size // 2, size // 8], ground.PATH_TOWN)
            self.assertEqual(cv.mat[size // 2, size * 7 // 8], ground.PATH_TOWN)
            self.assertEqual(cv.mat[round(size * 65 / 80), size // 4], ground.PARKING)

    def test_diagonal_kerbs(self):
        cv = ground.Canvas((0, 0, 120, 120), 300, 300, base=ground.SIDEWALK)
        cv2.line(cv.mat, (0, 180), (299, 124), ground.ASPHALT, 30)
        lines = ground.kerb_lines(cv)
        self.assertEqual(len(lines), 2)
        for p in lines:
            self.assertGreater(np.linalg.norm(p[-1] - p[0]), 115)
            self.assertLessEqual(len(p), 5)
            # 縁石は進行方向の左が車道。
            dx, dy = p[-1] - p[0]
            x, y = (p[0] + p[-1]) / 2
            road = ground.asphalt_test(cv)
            self.assertTrue(road(x - dy / 100, y + dx / 100))
            self.assertFalse(road(x + dy / 100, y - dx / 100))

    def test_island_tip(self):
        # 始点が鋭角の場合も輪を閉じ、両側の角には触れない。
        island = np.array([(0., 0.), (9., 2.), (9., -2.), (0., 0.)])
        p = ground._bevel_tips(island)
        np.testing.assert_allclose(p[0], p[-1])
        np.testing.assert_allclose(p[2:4], island[1:3])
        self.assertGreater(p[0, 0], 0)
        self.assertLess(p[0, 1], p[1, 1])
        np.testing.assert_allclose(ground._bevel_tips(island[:3]), island[:3])

    def test_lane_joins(self):
        class Local:
            local = staticmethod(lambda x, y: (x, y))

        nodes = {1: (0, 0, {}), 2: (10, 0, {}), 3: (18, 6, {})}
        ways = {1: ([1, 2, 3], dict(highway="primary", width="6", lanes="2"))}
        def never(*_):
            return False

        def draw(on_asphalt):
            _, lanes, *_ = streets.build_streets(
                MeshBuilder, ways, nodes, Local(), never, never, never, [], [], [],
                1, 2, 3, 4, (-20, -20, 40, 40), model_ground=True,
                flat_roads=True, on_asphalt=on_asphalt)
            return np.asarray(lanes.pos).reshape(-1, 4, 3)

        lanes = draw(None).reshape(4, 3, 4, 3)
        np.testing.assert_allclose(lanes[1][:, [1, 2]], lanes[2][:, [0, 3]])
        # 両端が車道でも途中に幅 1 m の島があれば、そこを横切る線は作らない。
        clipped = draw(lambda x, y: not (2 < x < 3 and y > 1))
        self.assertEqual(len(clipped), 11)


if __name__ == "__main__":
    unittest.main()
