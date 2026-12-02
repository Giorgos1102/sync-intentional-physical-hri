import numpy as np
import roboticstoolbox as rtb
from spatialmath import SE3
from math import pi
import roboticstoolbox as rtb

#Define ur3e parameters using DH params
ur3e = rtb.DHRobot([
    rtb.RevoluteDH(d=0.15185, alpha=pi/2),
    rtb.RevoluteDH(a=-0.24355),
    rtb.RevoluteDH(a=-0.2132),
    rtb.RevoluteDH(d=0.13105, alpha=pi/2),
    rtb.RevoluteDH(d=0.08535, alpha=-pi/2),
    rtb.RevoluteDH(d=0.0921)
], name='UR3e')

ur3e.tool = SE3(0, 0, 0.13)

# q_home = np.array([-90, -120, -110, -40, 90, 0]) * pi / 180
q_home = np.array([-40, -123, -103, -43, 90, 0]) * pi / 180
