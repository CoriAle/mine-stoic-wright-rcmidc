"""Host <-> simulator wire format: small JSON datagrams on localhost UDP.

host -> sim  (port 50101): one LeaderSample per input-arm reading. `arm` tells
             which physical arm it is (0, 1, ...), `kind` which kinematics to use
             ("leader" handle or "follower" gripper frame). `buttons.hold=true`
             means "do not follow" (used while the leader is being re-synced).
sim -> host  (port 50102): events, e.g. {"event": "switch", "active": 1}, so the
             host can re-sync a single leader to the posture it had for that robot.

The challenge's run.sh starts the container with --network=host, so 127.0.0.1
works in both directions. The receiver keeps only the newest sample per arm and
reports it stale after `timeout_s`: a dropped USB cable stops the robot.
"""
from __future__ import annotations

import json
import socket
import time
from dataclasses import dataclass, field

DEFAULT_PORT = 50101
FEEDBACK_PORT = 50102


@dataclass
class LeaderSample:
    q: list                      # 5 arm joints, radians, URDF convention
    grip: float                  # 0 released .. 1 squeezed
    seq: int = 0
    arm: int = 0
    kind: str = 'leader'
    stamp: float = field(default_factory=time.time)
    buttons: dict = field(default_factory=dict)

    @property
    def hold(self):
        return bool(self.buttons.get('hold'))

    def encode(self) -> bytes:
        return json.dumps({'v': 1, 'q': [round(float(v), 6) for v in self.q], 'grip': round(float(self.grip), 4),
                           'seq': self.seq, 'arm': self.arm, 'kind': self.kind, 't': self.stamp,
                           'b': self.buttons}).encode()

    @classmethod
    def decode(cls, payload: bytes) -> 'LeaderSample':
        d = json.loads(payload)
        if d.get('v') != 1 or len(d['q']) != 5:
            raise ValueError('bad leader datagram')
        return cls(q=[float(v) for v in d['q']], grip=float(d['grip']), seq=int(d['seq']),
                   arm=int(d.get('arm', 0)), kind=str(d.get('kind', 'leader')),
                   stamp=float(d['t']), buttons=dict(d.get('b', {})))


class UdpSender:
    def __init__(self, host='127.0.0.1', port=DEFAULT_PORT):
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, sample: LeaderSample):
        self.sock.sendto(sample.encode(), self.addr)


class UdpReceiver:
    """Non-blocking; `latest(arm)` drains the socket and returns that arm's newest sample, or None if stale."""

    def __init__(self, port=DEFAULT_PORT, host='0.0.0.0', timeout_s=0.25):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((host, port))
        self.sock.setblocking(False)
        self.timeout_s = timeout_s
        self.samples = {}          # arm -> (sample, received_at)

    def _drain(self):
        while True:
            try:
                payload, _ = self.sock.recvfrom(4096)
            except (BlockingIOError, InterruptedError):
                return
            try:
                sample = LeaderSample.decode(payload)
            except (ValueError, KeyError, json.JSONDecodeError):
                continue
            old = self.samples.get(sample.arm)
            if old is None or sample.seq >= old[0].seq or sample.seq < 10:   # small seq = streamer restarted
                self.samples[sample.arm] = (sample, time.monotonic())

    def latest(self, arm=0):
        self._drain()
        entry = self.samples.get(arm)
        if entry is None or time.monotonic() - entry[1] > self.timeout_s:
            return None
        return entry[0]

    def close(self):
        self.sock.close()


class EventChannel:
    """Tiny bidirectional event socket (sim sends, host polls)."""

    def __init__(self, bind_port=None, peer=('127.0.0.1', FEEDBACK_PORT)):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.peer = peer
        if bind_port is not None:
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.sock.bind(('0.0.0.0', bind_port))
            self.sock.setblocking(False)

    def send(self, **event):
        try:
            self.sock.sendto(json.dumps(event).encode(), self.peer)
        except OSError:
            pass

    def poll(self):
        events = []
        while True:
            try:
                payload, _ = self.sock.recvfrom(4096)
            except (BlockingIOError, InterruptedError):
                return events
            try:
                events.append(json.loads(payload))
            except json.JSONDecodeError:
                pass
