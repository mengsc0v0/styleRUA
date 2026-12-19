"""Plumbing check for robo.grasp (NOT a policy result).

libero_object task 2 seed 0: alphabet soup at a coordinate read from the
simulator state, so this only proves PyRUA-Lean -> RPent -> worker force
control works end to end.
"""

OBJ = (-0.1491, 0.0602, 0.0384)


def run(robo):
    x, y, z = OBJ
    robo.move_to([x, y, z + 0.15])
    robo.move_to([x, y, z + 0.02], step_clip=0.01, tol=0.004)
    g = robo.grasp(2.0)
    print("grasp:", g)
    lift = robo.move_to([x, y, z + 0.12], gripper=robo.CLOSE, step_clip=0.01, tol=0.004)
    print("lift reached:", lift.reached, "grip:", robo.grip_state())
    g2 = robo.grasp(5.0)
    print("re-grasp:", g2.settled, g2.force_n)
    robo.move_to([x, y, z + 0.04], gripper=robo.CLOSE, step_clip=0.008, tol=0.004)
    print("lowered grip:", robo.grip_state())
    rel = robo.release()
    print("release:", rel.final_gripper_opening, "grip:", robo.grip_state())
