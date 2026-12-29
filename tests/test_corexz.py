"""CoreXZ (Voron Switchwire): stepper_x = x + z, stepper_z = x - z, the bed
on stepper_y.  X and Z motors turn together in an X move, so they take the
joint path; the second position is a shift in Z, the only direction that
changes the angle between them.

Untested on a real machine; this checks the setup from the kinematics and
the solution on a simulated one.

    python -m unittest discover tests
"""
import cmath
import math
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    import test_hybrid4 as h4  # noqa: E402
    import test_joint_calibrate as tj  # noqa: E402
    from test_hybrid4 import calibrate, jc, measure, verify  # noqa: E402

NAMES = ["stepper_x", "stepper_y", "stepper_z"]
ROWS = {"stepper_x": (1.0, 0.0, 1.0), "stepper_y": (0.0, 1.0, 0.0),
        "stepper_z": (1.0, 0.0, -1.0)}
HYBRID = dict(ROWS, stepper_x=(1.0, 0.0, -1.0), stepper_z=(0.0, 0.0, 1.0))
PERIOD = 0.8


def runner(cls, names=NAMES, rows=ROWS):
    r = h4.runner(cls, h4.Kin(rows))
    r.pc.steppers = {n: h4.PSt() for n in names}
    r.pc.groups = [[n] for n in names]
    r.pc.group_frames = lambda: {}
    r.names, r.leaders = list(names), list(names)
    r.groups = [[n] for n in names]
    return r


def joint_runner(positions=2, names=NAMES):
    r = runner(jc.JointCalibration, names)
    r.hs, r.positions = [1, 2, 4, 8], positions
    r.tests_kinds = {"diag", "axes"}
    return r


@unittest.skipIf(np is None, "numpy needed")
class Setup(unittest.TestCase):
    def test_standard_calibration_points_to_joint(self):
        with self.assertRaises(RuntimeError) as e:
            runner(calibrate.Calibration).check_ready()
        for part in ("stepper_x moves Z", "JOINT=1", "MOVES=1"):
            self.assertIn(part, str(e.exception))

    def test_y_alone_and_hybrid_corexz(self):
        # the bed motor alone; hybrid_corexz: Z stands in an X move
        for names, rows in ((["stepper_y"], ROWS),
                            (["stepper_x", "stepper_y"], HYBRID)):
            r = runner(calibrate.Calibration, names, rows)
            r.check_ready()
            self.assertEqual(sorted(r.motors), names)
        np.testing.assert_allclose(r.motors["stepper_x"].u, [1, 0, 0],
                                   atol=1e-9)

    def test_z_only_motor_refused(self):
        r = joint_runner()
        r.toolhead = h4.Toolhead(h4.Kin(HYBRID))
        with self.assertRaises(RuntimeError) as e:
            r.check_ready()
        self.assertIn("stepper_z does not move with X or Y",
                      str(e.exception))

    def test_plan(self):
        r = joint_runner(None)          # default: 2 positions here
        r.check_ready()
        self.assertEqual([r.motors[n].isolated for n in NAMES],
                         [False, True, False])
        tests = {t["name"]: t for t in r.plan_tests()}
        self.assertEqual(sorted(tests), ["X", "X @2", "diag stepper_y"])
        for n in ("X", "X @2"):
            self.assertEqual(tests[n]["turning"],
                             [("stepper_x", 1), ("stepper_z", 1)])
            np.testing.assert_allclose(tests[n]["m"].u, [1, 0, 0])
        np.testing.assert_allclose(
            tests["X @2"]["center"] - tests["X"]["center"],
            [0, 0, PERIOD / 6], atol=1e-9)

    def test_second_height_outside_the_range(self):
        r = joint_runner()
        r._center_z = lambda: (np.array([150.0, 150.0, 300.0]), 300.0)
        r.check_ready()
        self.assertNotIn("X @2", [t["name"] for t in r.plan_tests()])
        self.assertTrue(any("second position left out" in x
                            for x in r.gcmd.lines))

    def test_z_motor_left_out_of_steppers(self):
        r = joint_runner(names=["stepper_x", "stepper_y"])
        r.check_ready()
        self.assertEqual([t["name"] for t in r.plan_tests()],
                         ["diag stepper_y"])
        self.assertTrue(any("X left out (stepper_z turns too" in x
                            for x in r.gcmd.lines))

    def test_verify_moves(self):
        r = runner(verify.Verification)
        r.by_moves, r.moves, r.isolate = True, {}, False
        r.check_ready()
        r.use_moves()
        self.assertEqual(r.moves, {
            "move X": [["stepper_x", 1], ["stepper_z", 1]],
            "move Y": [["stepper_y", 1]]})


class Stop(Exception):
    pass


@unittest.skipIf(np is None, "numpy needed")
class Height(unittest.TestCase):
    def test_cruise_moves_to_the_height_first(self):
        # the Z shift of the second position is really driven, once, and
        # before the stroke's start; back at the first position too
        log = []

        def halt():
            raise Stop()
        r = joint_runner()
        r.check_ready()
        tests = {t["name"]: t for t in r.plan_tests()}
        r.toolhead = types.SimpleNamespace(
            manual_move=lambda p, v: log.append(list(p)),
            set_max_velocities=lambda *a: None, dwell=lambda t: None,
            wait_moves=halt)
        r.machine_accel, r.travel_speed = 1000.0, 100.0
        r.begin()
        self.assertEqual(log[0], [None, None, 20.0])

        def heights(name):
            del log[:]
            with self.assertRaises(Stop):
                r.with_center(tests[name], r.cruise, tests[name]["m"],
                              50.0, 1, 40.0)
            self.assertIsNotNone(log[-1][0])      # XY comes last
            return [p[2] for p in log if p[2] is not None]
        self.assertEqual(heights("X"), [])
        self.assertAlmostEqual(heights("X @2")[0], 20.0 + PERIOD / 6)
        self.assertEqual(heights("X @2"), [])
        self.assertEqual(heights("X"), [20.0])


@unittest.skipIf(np is None, "numpy needed")
class Solution(unittest.TestCase):
    """Residual vibration over all heights on a simulated CoreXZ whose Z
    response is weak (10 % of X), with accelerometer noise."""

    def residual(self, positions, seed):
        rng = np.random.default_rng(seed)
        r = joint_runner(positions)
        r.check_ready()
        tests = [t for t in r.plan_tests() if t["name"].startswith("X")]
        pair = ("stepper_x", "stepper_z")
        err = {(s, d, h): cmath.rect(0.008 / h * rng.uniform(0.5, 1.5),
                                     rng.uniform(-3, 3))
               for s in pair for d in (0, 1) for h in tj.HS}
        gain = {"stepper_x": np.array([40, 1, 8], complex),
                "stepper_z": np.array([42, -1, 0], complex)}
        k = 2 * math.pi / PERIOD
        angle0 = rng.uniform(0, 2 * math.pi)

        def plant(z, sgn, cs, noise=0.0):
            out = {}
            for h in tj.HS:
                a = noise * (rng.normal(size=3) + 1j * rng.normal(size=3))
                for s in pair:
                    # angle against stepper_x: rows differ by -2 in Z
                    ph = 0.0 if s == "stepper_x" else angle0 + k * (
                        ROWS[s][2] - ROWS["stepper_x"][2]) * z
                    a = a + gain[s] * cmath.exp(1j * h * ph) * (
                        err[(s, int(sgn > 0), h)]
                        + cs.get(s, {}).get(h, 0j))
                out[h] = a
            return out
        cal = tj.make(None, [[s] for s in pair], {})
        cal.one_run = lambda t, v, sgn, delta, cs, hs, bare=False, \
            kind=None: (plant(t["center"][2], sgn, cs, 0.003), 0.004)
        sol, _ = cal.at_speed(50.0, tests, {}, 1, 1)
        before = after = 0.0
        for z in np.linspace(20.0, 20.4, 21):
            for sgn in (1, -1):
                cs = {s: {h: sol.get(((s, int(sgn > 0)), h), 0j)
                          for h in tj.HS} for s in pair}
                for acc, c in ((0, {}), (1, cs)):
                    p = sum(np.linalg.norm(x) ** 2
                            for x in plant(z, sgn, c).values())
                    if acc:
                        after += p
                    else:
                        before += p
        return math.sqrt(after / before)

    def test_all_heights(self):
        one = [self.residual(1, s) for s in range(8)]
        two = [self.residual(2, s) for s in range(8)]
        self.assertLess(max(two), 0.1)
        self.assertGreater(np.median(one), 2.0 * np.median(two))


@unittest.skipIf(np is None, "numpy needed")
class SeparateUnits(unittest.TestCase):
    """X + Z and Y never turn in the same move: one unit's failure must
    not cost the other its result (first run on a Switchwire: H2 at
    100 mm/s, X moves -55..-70 %, thrown away because of Y-)."""
    PAIR = ("stepper_x", "stepper_z")

    def setUp(self):
        r = joint_runner()
        r.check_ready()
        self.tests = r.plan_tests()

    def test_units(self):
        self.assertEqual(jc.units_of(self.tests),
                         [["stepper_x", "stepper_z"], ["stepper_y"]])

        def moves(*turning):
            return [{"turning": [(s, 1) for s in t]} for t in turning]
        # CoreXY: X and Y moves tie A and B, whatever the order
        for t in (("a", "ab"), ("a", "b", "ab"), ("ab", "b")):
            self.assertEqual(jc.units_of(moves(*t)), [["a", "b"]])

    def run_speed(self, bad):
        """at_speed() where the check runs of the 'bad' motors' moves read
        three times the uncorrected vibration."""
        err = {(s, d, h): cmath.rect(0.006 / h, 0.7 * h + d + len(s) * ord(
            s[-1])) for s in NAMES for d in (0, 1) for h in tj.HS}
        gain = {"stepper_x": np.array([40, 1, 8], complex),
                "stepper_z": np.array([42, -1, -9], complex),
                "stepper_y": np.array([1, 40, 2], complex)}

        def one_run(t, v, sgn, delta, cs, hs, bare=False, kind=None):
            z = t["center"][2]
            out = {}
            for h in tj.HS:
                a = np.zeros(3, dtype=complex)
                for s, _ in t["turning"]:
                    ph = 0.0 if s != "stepper_z" else 1.0 - 4 * math.pi \
                        / PERIOD * z
                    e = err[(s, int(sgn > 0), h)]
                    c = cs.get(s, {}).get(h, 0j)
                    if kind == "check" and s in bad:
                        e, c = 3 * e, 0j
                    a = a + gain[s] * cmath.exp(1j * h * ph) * (e + c)
                out[h] = a
            return out, 1e-5
        cal = tj.make(None, [[s] for s in NAMES], {})
        cal.one_run = one_run
        sol, _ = cal.at_speed(100.0, self.tests, {}, 1, 1)
        got = set(k[0] for (k, h), c in sol.items() if abs(c) > 1e-9)
        return got, cal

    def test_each_unit_on_its_own(self):
        self.assertEqual(self.run_speed(())[0], set(NAMES))
        got, cal = self.run_speed(("stepper_y",))
        self.assertEqual(got, set(self.PAIR))
        self.assertIn("[stepper_y]", cal.lines[-1])
        self.assertIn("worse on diag stepper_y", cal.lines[-1])
        g = cal.gains[100.0]
        self.assertLess(g[(2, self.PAIR)][1], g[(2, self.PAIR)][0])
        self.assertEqual(*g[(2, ("stepper_y",))])
        self.assertEqual(self.run_speed(self.PAIR)[0], {"stepper_y"})

    def test_interpolation_check_only_its_own_moves(self):
        cal = tj.make(None, [[s] for s in NAMES], {})
        cal.hs, cal.model = [2], "table"
        cal.hold_rules = lambda n: ()
        ran = []

        def one_run(t, v, sgn, delta, cs, hs, bare=False, kind=None):
            ran.append(t["name"])
            return {h: np.ones(3, dtype=complex) for h in hs}, 1e-6
        cal.one_run = one_run
        current = {(v, (s, d), 2): 0.001 + 0j for v in (10.0, 20.0, 30.0)
                   for s in NAMES for d in (0, 1)}
        cal.gains = {20.0: {(2, self.PAIR): [1.0, 0.2],
                            (2, ("stepper_y",)): [1.0, 0.6]}}
        cal.interp_check(self.tests, [10.0, 20.0, 30.0], current, [])
        self.assertEqual(set(ran), {"diag stepper_y"})
        # as good without it: Y's point goes, X + Z keep theirs
        self.assertEqual(set(k[1][0] for k in current if k[0] == 20.0),
                         set(self.PAIR))


if __name__ == "__main__":
    unittest.main()
