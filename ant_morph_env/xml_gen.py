"""Procedural MJCF XML Generator for 3-, 4-, and 6-Legged Morphological Ant Creatures."""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple
import numpy as np


class ProceduralAntXMLGenerator:
    """Generates dynamic MuJoCo MJCF XML strings for variable-morphology Ant creatures."""

    def __init__(self, base_leg_unit: float = 0.2) -> None:
        self.base_leg_unit = float(base_leg_unit)

    @staticmethod
    def compute_leg_scales(
        w_1: float = 0.0, w_2: float = 0.0, w_3: float = 0.0
    ) -> Tuple[float, float, float, float]:
        """Computes (s_front, s_back, s_left, s_right) according to Table 4.1."""
        w1_n = float(np.clip(w_1, 0.0, 1000.0)) / 1000.0
        w2_n = float(np.clip(w_2, 0.0, 1000.0)) / 1000.0
        w3_n = float(np.clip(w_3, 0.0, 1000.0)) / 1000.0

        s_front = 1.0 + 1.2 * w1_n
        s_back = 1.0 - 0.65 * w2_n
        s_left = 1.0 + 0.45 * w3_n
        s_right = 1.0 - 0.45 * w3_n
        return s_front, s_back, s_left, s_right

    def generate_xml(
        self,
        tweak_vector: np.ndarray | None = None,
        num_legs: int = 4,
        leg_angles: Optional[Sequence[float]] = None,
        leg_pos_shifts_deg: Optional[Sequence[Tuple[float, float]]] = None,
    ) -> str:
        """Generates a complete MuJoCo MJCF XML string for a 3-, 4-, 5-, or 6-legged Ant."""
        if tweak_vector is None:
            w = np.zeros(12, dtype=np.float64)
        else:
            w = np.asarray(tweak_vector, dtype=np.float64).flatten()
            if w.shape[0] < 12:
                w = np.pad(w, (0, 12 - w.shape[0]))

        s_front, s_back, s_left, s_right = self.compute_leg_scales(w[0], w[1], w[2])
        s_mid = 0.5 * (s_front + s_back)

        # Define canonical leg configurations:
        # (leg_idx, dx, dy, ankle_ax, ankle_ay, ankle_range, scale_factor, is_left)
        # Non-mirrored limb-local joint conventions across ALL legs (left, right, front, back):
        # - Hip hinge axis is always (0, 0, +1) with range "-30 30" so +command/+angle always
        #   turns the limb to its own LEFT (top-down counter-clockwise looking outward hip -> foot).
        # - Ankle hinge axis follows outward-orthogonal (-dy, dx, 0) with range "30 70" so
        #   +command/+angle always turns the ankle DOWN (-z).
        all_leg_specs = [
            # Leg 1: Front-Left (+x, +y)
            (1, 1.0, 1.0, -1.0, 1.0, "30 70", s_front * s_left, True),
            # Leg 2: Back-Left (-x, +y)
            (2, -1.0, 1.0, -1.0, -1.0, "30 70", s_back * s_left, True),
            # Leg 3: Back-Right (-x, -y)
            (3, -1.0, -1.0, 1.0, -1.0, "30 70", s_back * s_right, False),
            # Leg 4: Front-Right (+x, -y)
            (4, 1.0, -1.0, 1.0, 1.0, "30 70", s_front * s_right, False),
            # Leg 5: Middle-Left (Hexapod, +y)
            (5, 0.0, 1.25, -1.0, 0.0, "30 70", s_mid * s_left, True),
            # Leg 6: Middle-Right (Hexapod, -y)
            (6, 0.0, -1.25, 1.0, 0.0, "30 70", s_mid * s_right, False),
        ]

        if leg_angles is not None or num_legs == 5:
            angles = (
                list(leg_angles)
                if leg_angles is not None
                else [(i / float(num_legs)) * 2.0 * math.pi for i in range(num_legs)]
            )
            active_specs = []
            sqrt2 = math.sqrt(2.0)
            for idx, theta in enumerate(angles, start=1):
                c = math.cos(float(theta))
                s = math.sin(float(theta))
                dx = sqrt2 * c
                dy = sqrt2 * s
                # Orthogonal horizontal hinge axis so +range always flexes the foot downward (-z)
                ax = -s
                ay = c
                s_fb = s_front if c >= 0.0 else s_back
                s_lr = s_left if s >= 0.0 else s_right
                active_specs.append(
                    (idx, dx, dy, ax, ay, "30 70", s_fb * s_lr, s >= 0.0)
                )
        elif num_legs == 3:
            active_specs = all_leg_specs[:3]
        elif num_legs == 6:
            active_specs = all_leg_specs[:6]
        else:
            active_specs = all_leg_specs[:4]

        max_scale = max(max(spec[6] for spec in active_specs), 1.0)
        torso_z = min(1.35, max(0.75, 0.75 * max_scale))

        leg_bodies_xml = []
        actuators_xml = []

        u0 = self.base_leg_unit
        for spec_idx, (leg_id, dx, dy, ax, ay, a_range, scale, is_left) in enumerate(active_specs):
            # Clamp combined scale to >= 0.22 so capsule lengths remain well-conditioned
            eff_scale = max(0.22, float(scale))
            p1x = u0 * dx * eff_scale
            p1y = u0 * dy * eff_scale
            p2x = 2.0 * p1x
            p2y = 2.0 * p1y

            # Optional per-leg 3D mounting shift: (shift_x_deg [up/down], shift_y_deg [left/right])
            sx_deg = 0.0
            sy_deg = 0.0
            if leg_pos_shifts_deg is not None and spec_idx < len(leg_pos_shifts_deg):
                pair = leg_pos_shifts_deg[spec_idx]
                if pair is not None and len(pair) >= 2:
                    sx_deg = float(pair[0])
                    sy_deg = float(pair[1])

            if abs(sx_deg) <= 1e-9 and abs(sy_deg) <= 1e-9:
                leg_body_open = f'<body name="leg_{leg_id}" pos="0 0 0">'
            else:
                theta0 = math.atan2(float(dy), float(dx))
                dx_rad = math.radians(sx_deg)  # +up (+Z), -down (-Z)
                dy_rad = math.radians(sy_deg)  # +left (CCW around +Z), -right (CW around +Z)
                cx = math.cos(0.5 * dx_rad)
                sx = math.sin(0.5 * dx_rad)
                cy = math.cos(0.5 * dy_rad)
                sy = math.sin(0.5 * dy_rad)
                # Hamilton product q = q_z(dy_rad) * q_elev(theta0, dx_rad)
                w1, x1, y1, z1 = cy, 0.0, 0.0, sy
                w2, x2, y2, z2 = cx, sx * math.sin(theta0), -sx * math.cos(theta0), 0.0
                qw = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
                qx = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
                qy = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
                qz = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
                q_norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
                if q_norm > 1e-12:
                    qw /= q_norm
                    qx /= q_norm
                    qy /= q_norm
                    qz /= q_norm
                leg_body_open = (
                    f'<body name="leg_{leg_id}" pos="0 0 0" '
                    f'quat="{qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}">'
                )

            # Asymmetric default foot friction matching Ant-v4 (1.9 left vs 0.9 right)
            foot_friction = "1.9 0.1 0.1" if is_left else "0.9 0.1 0.1"

            body_str = f"""
      {leg_body_open}
        <geom name="aux_{leg_id}_geom" type="capsule" size="0.08" fromto="0.0 0.0 0.0 {p1x:.4f} {p1y:.4f} 0.0" friction="{foot_friction}"/>
        <body name="aux_{leg_id}" pos="{p1x:.4f} {p1y:.4f} 0">
          <joint name="hip_{leg_id}" type="hinge" pos="0.0 0.0 0.0" axis="0 0 1" range="-30 30" armature="1" damping="1"/>
          <geom name="leg_{leg_id}_geom" type="capsule" size="0.08" fromto="0.0 0.0 0.0 {p1x:.4f} {p1y:.4f} 0.0" friction="{foot_friction}"/>
          <body name="foot_{leg_id}" pos="{p1x:.4f} {p1y:.4f} 0">
            <joint name="ankle_{leg_id}" type="hinge" pos="0.0 0.0 0.0" axis="{ax:.4f} {ay:.4f} 0.0" range="{a_range}" armature="1" damping="1"/>
            <geom name="ankle_{leg_id}_geom" type="capsule" size="0.08" fromto="0.0 0.0 0.0 {p2x:.4f} {p2y:.4f} 0.0" friction="{foot_friction}"/>
          </body>
        </body>
      </body>"""
            leg_bodies_xml.append(body_str)

            actuators_xml.append(
                f'    <motor name="hip_{leg_id}_motor" joint="hip_{leg_id}" ctrllimited="true" ctrlrange="-1.0 1.0" gear="150"/>'
            )
            actuators_xml.append(
                f'    <motor name="ankle_{leg_id}_motor" joint="ankle_{leg_id}" ctrllimited="true" ctrlrange="-1.0 1.0" gear="150"/>'
            )

        legs_joined = "\n".join(leg_bodies_xml)
        actuators_joined = "\n".join(actuators_xml)

        xml_str = f"""<mujoco model="morphological_ant">
  <compiler angle="degree" coordinate="local" inertiafromgeom="true"/>
  <option integrator="RK4" timestep="0.01"/>
  <custom>
    <numeric data="0.0 0.0 {torso_z:.4f} 1.0 0.0 0.0 0.0" name="init_qpos"/>
  </custom>
  <default>
    <joint armature="1" damping="1" limited="true"/>
    <geom conaffinity="0" condim="3" density="5.0" friction="1.0 0.5 0.5" margin="0.01" rgba="0.8 0.6 0.4 1"/>
  </default>
  <asset>
    <texture builtin="gradient" height="100" rgb1="1 1 1" rgb2="0 0 0" type="skybox" width="100"/>
    <texture builtin="flat" height="1278" mark="cross" markrgb="1 1 1" name="texgeom" random="0.01" rgb1="0.8 0.6 0.4" rgb2="0.8 0.6 0.4" type="cube" width="127"/>
    <texture builtin="checker" height="100" name="texplane" rgb1="0 0 0" rgb2="0.8 0.8 0.8" type="2d" width="100"/>
    <material name="MatPlane" reflectance="0.5" shininess="1" specular="1" texrepeat="60 60" texture="texplane"/>
    <material name="geom" texture="texgeom" texuniform="true"/>
    <hfield name="terrain" nrow="32" ncol="32" size="12 12 0.18 0.1"/>
  </asset>
  <worldbody>
    <light cutoff="100" diffuse="1 1 1" dir="-0 0 -1.3" directional="true" exponent="1" pos="0 0 1.3" specular=".1 .1 .1"/>
    <geom conaffinity="1" condim="3" material="MatPlane" name="floor" pos="0 0 0" rgba="0.8 0.9 0.8 1" size="40 40 40" type="plane"/>
    <geom conaffinity="1" condim="3" name="terrain_hfield" type="hfield" hfield="terrain" pos="0 0 -0.001" rgba="0.7 0.8 0.7 1"/>
    <body name="torso" pos="0 0 {torso_z:.4f}">
      <camera name="track" mode="trackcom" pos="0 -3 0.3" xyaxes="1 0 0 0 0 1"/>
      <geom name="torso_geom" pos="0 0 0" size="0.25" type="sphere"/>
      <joint armature="0" damping="0" limited="false" margin="0.01" name="root" pos="0 0 0" type="free"/>
{legs_joined}
    </body>
  </worldbody>
  <actuator>
{actuators_joined}
  </actuator>
</mujoco>
"""
        return xml_str
