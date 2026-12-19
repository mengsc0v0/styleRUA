"""Continuous grip-force control for LIBERO's Panda gripper (worker-side patch).

robosuite's ``PandaGripper.format_action`` only takes the *sign* of the gripper
action and moves its internal target by a fixed 0.2 per control step, which
quantises the grip force to ~4 N steps.  While a force target is set, this
module replaces that with a per-control-step integral controller on the
measured finger/object normal force:

    width -= clip(Ki * (F_target - F_measured), closing <= rate, opening <= 4 * rate)

The actuator is a position servo (kp = 1000 N/m), so the width target is a
continuous force knob once the fingers touch the object, and ``rate`` bounds
how fast the force can build up (the closing-peak knob).

Semantics while a target is set (``Grip.set_force``):
  * action >= 0 (``0`` or ``+1``) -> keep controlling to the target force;
  * action <  0 (open)            -> leave force control, stock behaviour.
"""

from __future__ import annotations

import numpy as np

KP = 1000.0  # N/m, gripper actuator position gain (panda_gripper.xml)
FRICTIONLOSS = 1.0  # N, finger joint dry friction (panda_gripper.xml): the finger only moves once |kp*lead| exceeds it
DAMPING = 100.0  # N*s/m, finger joint damping
DT_CTRL = 0.05  # s per control step (20 Hz)
W_OPEN = 0.04  # m, actuator ctrl at fully open (ctrl = 0.02 * (1 + c), c = +1 open)
FINGER_INDEX = {  # body name -> finger index (0 = joint1 side, 1 = joint2 side)
    "gripper0_right_leftfinger": 0,
    "gripper0_right_finger_joint1_tip": 0,
    "gripper0_right_rightfinger": 1,
    "gripper0_right_finger_joint2_tip": 1,
}
ROBOT_PREFIXES = ("robot0", "gripper0", "mount0")


class _Grip:
    """Process-wide state; one simulator per worker process."""

    def __init__(self) -> None:
        self.rob = None
        self.target_n: float | None = None
        self.approach = 0.0005  # m per control step while no finger touches yet
        self.rate = 0.0005  # m per control step the width may close by once touching
        self.mode = "max"  # "max": no finger exceeds the target; "mean": the two-finger average does
        self.contact_n = 0.03  # N: below this mean force the fingers are "not touching"
        self.ki = 0.4 / KP  # m per N of force error per control step (1-step measurement delay: keep < 1)
        self.width = W_OPEN
        self._acc = np.zeros(2)  # per-finger force summed over this control step's substeps
        self._n = 0
        self.f_last = np.zeros(2)  # per-finger force averaged over the previous control step
        self._cache = None
        self.log: list[tuple[float, float, float, float]] = []  # (target, F0, F1, width)

    def _maps(self, m):
        import mujoco

        if self._cache is None or self._cache[0] != id(m):
            fing = {}
            robot = set()
            a1 = m.nu - 2  # finger_joint1 actuator (ctrl 0..0.04 = width)
            self.qadr1 = int(m.jnt_qposadr[m.actuator_trnid[a1, 0]])
            for i in range(m.nbody):
                name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or ""
                if name in FINGER_INDEX:
                    fing[i] = FINGER_INDEX[name]
                if name.startswith(ROBOT_PREFIXES):
                    robot.add(i)
            self._cache = (id(m), fing, robot)
        return self._cache[1], self._cache[2]

    def substep(self) -> None:
        """Called after every physics substep: accumulate finger-object normal force."""
        import mujoco

        m, d = self.rob.sim.model._model, self.rob.sim.data._data
        fing, robot = self._maps(m)
        f = np.zeros(2)
        f6 = np.zeros(6)
        for i in range(int(d.ncon)):
            c = d.contact[i]
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            for fb, other in ((b1, b2), (b2, b1)):
                if fb in fing and other not in robot:
                    mujoco.mj_contactForce(m, d, i, f6)
                    f[fing[fb]] += abs(float(f6[0]))
        self._acc += f
        self._n += 1

    def update(self) -> float:
        """Once per control step: approach until touching, then integrate the force error."""
        if self._n:
            self.f_last = self._acc / self._n
        self._acc[:] = 0.0
        self._n = 0
        f = float(self.f_last.max() if self.mode == "max" else self.f_last.mean())
        q1 = float(self.rob.sim.data._data.qpos[self.qadr1])  # actual finger-1 position (0..0.04)
        if f < self.contact_n:
            # approaching: the finger is a damped servo with dry friction, so it advances at
            # speed v when the position target leads it by (friction + damping * v) / kp.  The
            # approach speed therefore also sets the contact force (~ damping * v).
            lead = (FRICTIONLOSS + DAMPING * self.approach / DT_CTRL) / KP
            self.width = float(np.clip(q1 - lead, 0.0, W_OPEN))
        else:
            err = float(self.target_n) - f  # > 0: squeeze harder
            step = float(np.clip(-self.ki * err, -self.rate, 4.0 * self.rate))
            self.width = float(np.clip(self.width + step, 0.0, W_OPEN))
        self.log.append((float(self.target_n), float(self.f_last[0]), float(self.f_last[1]), self.width))
        return self.width

    def set_force(self, newtons: float, approach_mm: float | None = None, build_mm: float | None = None) -> None:
        """Target per-finger mean normal force; ``approach_mm`` = closing speed before touch,
        ``build_mm`` = how fast the squeeze may build after touch (both mm per control step)."""
        if approach_mm is not None:
            self.approach = float(approach_mm) * 1e-3
        if build_mm is not None:
            self.rate = float(build_mm) * 1e-3
        self.target_n = float(newtons)

    def clear(self) -> None:
        self.target_n = None


Grip = _Grip()
_PATCHED = False


def install(rob) -> None:
    """Hook one robosuite env (per-substep force) and patch ``PandaGripper`` once."""
    global _PATCHED
    Grip.rob = rob
    if not getattr(rob, "_force_grip_hooked", False):
        orig = rob._update_observables

        def hooked(*a, **k):
            r = orig(*a, **k)
            Grip.substep()
            return r

        rob._update_observables = hooked
        rob._force_grip_hooked = True
    if _PATCHED:
        return
    from robosuite.models.grippers.panda_gripper import PandaGripper

    orig_format = PandaGripper.format_action

    def format_action(self, action):
        if Grip.target_n is not None:
            if float(np.asarray(action).ravel()[0]) < 0.0:
                Grip.clear()  # open: hand the gripper back to the stock behaviour
            else:
                c = Grip.update() / (0.5 * W_OPEN) - 1.0
                self.current_action = np.array([c, -c])
                return self.current_action
        Grip.width = 0.5 * W_OPEN * (1.0 + float(self.current_action[0]))  # stay in sync with stock
        return orig_format(self, action)

    PandaGripper.format_action = format_action
    _PATCHED = True
