"""The AC planar frame and the OCD Monza frame, and AC-style telemetry packets.

AC Gym telemetry (dasGringuen/assetto_corsa_gym, as read by rlsetup.assetto.driving and style_rl.drive.ac_obs): the planar position is
(world_position_x, world_position_y) = (AC Z, AC X); the planar world velocity is (velocity_z, velocity_x); yaw is the heading in that
plane (body v_x = cos(yaw) velocity_z + sin(yaw) velocity_x); tyre contact headings (x, z) give the angle atan2(x, z) in that plane.
world_position_z is the road height (AC Y, up).

Frame maps AC planar coordinates into the OCD frame: p_ocd = R(theta) p_ac + t (a proper rotation, no mirror, no scale). Under it every
heading gains theta; speeds, yaw rate, slip ratios and the steering angle (a difference of headings) are unchanged.
"""
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

PACKET_PLANAR = ('world_position_x', 'world_position_y', 'velocity_z', 'velocity_x', 'yaw')
WHEELS = ('FL', 'FR', 'RL', 'RR')


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class Frame:
    theta_rad: float = 0.0
    tx_m: float = 0.0
    ty_m: float = 0.0

    @property
    def rot(self):
        c, s = math.cos(self.theta_rad), math.sin(self.theta_rad)
        return np.array([[c, -s], [s, c]])

    def to_ocd(self, xy):
        return np.asarray(xy, float) @ self.rot.T + np.array([self.tx_m, self.ty_m])

    def to_ac(self, xy):
        return (np.asarray(xy, float) - np.array([self.tx_m, self.ty_m])) @ self.rot

    def heading_to_ac(self, heading):
        return wrap(float(heading) - self.theta_rad)

    def packet_to_ocd(self, packet):
        """A copy of an AC packet in the OCD frame (positions, world velocity, yaw and tyre headings rotated; the rest unchanged)."""
        out = dict(packet)
        p = self.to_ocd([float(packet['world_position_x']), float(packet['world_position_y'])])
        out['world_position_x'], out['world_position_y'] = float(p[0]), float(p[1])
        v = self.rot @ np.array([float(packet['velocity_z']), float(packet['velocity_x'])])
        out['velocity_z'], out['velocity_x'] = float(v[0]), float(v[1])
        out['yaw'] = wrap(float(packet['yaw']) + self.theta_rad)
        for w in WHEELS:
            kx, kz = f'tyreContactHeading_{w}_x', f'tyreContactHeading_{w}_z'
            if kx in packet and kz in packet:
                a = math.atan2(float(packet[kx]), float(packet[kz])) + self.theta_rad
                out[kx], out[kz] = math.sin(a), math.cos(a)
        return out

    def to_dict(self):
        return asdict(self)

    def save(self, path, **extra):
        Path(path).write_text(json.dumps({'frame': self.to_dict(), **extra}, indent=1, default=float))

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text())['frame'])


def state_of_packet(p):
    """The OCD-style state dict (style_rl.drive.backend) of a packet that is already in the OCD frame (no yaw_rate: callers difference yaw)."""
    yaw = float(p['yaw'])
    c, s = math.cos(yaw), math.sin(yaw)
    wz, wx = float(p['velocity_z']), float(p['velocity_x'])
    vx, vy = c * wz + s * wx, -s * wz + c * wx
    return {'time_s': float(p['timestamp_ac']), 'x': float(p['world_position_x']), 'y': float(p['world_position_y']), 'yaw': yaw,
            'vx': vx, 'vy': vy, 'speed': math.hypot(vx, vy), 'slip_rl': float(p['tyre_slip_ratio_rl']), 'slip_rr': float(p['tyre_slip_ratio_rr'])}


def packet_of_state(st, *, steps=0, rear_heading=None, tyres_out=0, height=0.0):
    """An AC-style packet (OCD frame) for an OCD state: what the AC side would read if the game were OCD. The steering angle is put into the
    front tyre headings (front = rear + steer_actual), so road_angle(packet, 0) returns it."""
    yaw = float(st['yaw'])
    c, s = math.cos(yaw), math.sin(yaw)
    vx, vy = float(st['vx']), float(st['vy'])
    rear = yaw if rear_heading is None else float(rear_heading)
    front = rear + float(st['steer_actual'])
    p = {'steps': int(steps), 'timestamp_ac': float(st['time_s']), 'world_position_x': float(st['x']), 'world_position_y': float(st['y']),
         'world_position_z': float(height), 'yaw': yaw, 'velocity_z': c * vx - s * vy, 'velocity_x': s * vx + c * vy,
         'speed': math.hypot(vx, vy), 'tyre_slip_ratio_rl': float(st['slip_rl']), 'tyre_slip_ratio_rr': float(st['slip_rr']),
         'numberOfTyresOut': int(tyres_out)}
    for w in WHEELS:
        a = front if w[0] == 'F' else rear
        p[f'tyreContactHeading_{w}_x'], p[f'tyreContactHeading_{w}_z'] = math.sin(a), math.cos(a)
    return p
