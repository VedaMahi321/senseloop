"""Sensing exposure through the core network.

A Sensing Function (SnF) collects RAN sensing tracks and an exposure function
offers them to authorised application functions (AFs) as events, never as raw
I/Q. The pattern follows public 3GPP exposure designs: CAPIF onboarding and
authorisation (TS 23.222) and NEF event subscriptions (TS 23.502 clause 4.15,
TS 29.522). Sensing in the core is a 3GPP Release 20 study item; no
standardised sensing API is implemented or claimed here.

Privacy controls applied before anything leaves the core:
* positions coarsened to a grid (default 2 m);
* track identifiers replaced by pseudonyms that rotate every `rotate_s`;
* per-AF area restriction and event quota;
* every delivery logged with a sequence number.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass, field


def _point_in_poly(x, y, poly):
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]; x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
            inside = not inside
    return inside


@dataclass
class Subscription:
    sub_id: str
    af_id: str
    area: list
    events: tuple
    quota: int
    delivered: int = 0
    inside: set = field(default_factory=set)


class CapifCore:
    """Minimal CAPIF: onboard an AF, issue an HMAC token scoped to an API."""
    def __init__(self):
        self._key = secrets.token_bytes(32)
        self.afs = {}

    def onboard(self, af_id: str, apis: tuple[str, ...]):
        self.afs[af_id] = set(apis)
        return self.token(af_id, apis[0])

    def token(self, af_id, api):
        if api not in self.afs.get(af_id, set()):
            raise PermissionError("AF not authorised for this API")
        msg = f"{af_id}|{api}".encode()
        return hmac.new(self._key, msg, hashlib.sha256).hexdigest()

    def check(self, af_id, api, token):
        try:
            return hmac.compare_digest(token, self.token(af_id, api))
        except PermissionError:
            return False


class SensingExposure:
    API = "sensing-events"

    def __init__(self, capif: CapifCore, grid_m=2.0, rotate_s=10.0):
        self.capif, self.grid, self.rotate_s = capif, grid_m, rotate_s
        self.subs: dict[str, Subscription] = {}
        self.outbox: list[dict] = []
        self._seq = 0
        self._salt = secrets.token_hex(8)

    def subscribe(self, af_id, token, area, events=("zone_entry", "zone_exit", "rotor_detected"), quota=1000):
        if not self.capif.check(af_id, self.API, token):
            raise PermissionError("invalid token")
        sid = secrets.token_hex(4)
        self.subs[sid] = Subscription(sid, af_id, area, tuple(events), quota)
        return sid

    def _pseudonym(self, tid, t):
        epoch = int(t // self.rotate_s)
        return hashlib.sha256(f"{self._salt}|{tid}|{epoch}".encode()).hexdigest()[:10]

    def _coarse(self, v):
        return round(round(v / self.grid) * self.grid, 3)

    def ingest(self, t, tracks, rotor_tracks=frozenset(), t_sensed=None):
        """Called by the Sensing Function each frame with confirmed tracks."""
        for s in self.subs.values():
            now_inside = set()
            for tr in tracks:
                x, y = tr.x[0], tr.x[1]
                if _point_in_poly(x, y, s.area):
                    now_inside.add(tr.tid)
                    if "zone_entry" in s.events and tr.tid not in s.inside:
                        self._emit(s, t, "zone_entry", tr, t_sensed)
                    if "rotor_detected" in s.events and tr.tid in rotor_tracks:
                        self._emit(s, t, "rotor_detected", tr, t_sensed)
            if "zone_exit" in s.events:
                for tid in s.inside - now_inside:
                    self._emit_exit(s, t, tid)
            s.inside = now_inside

    def _emit(self, s, t, kind, tr, t_sensed):
        if s.delivered >= s.quota:
            return
        self._seq += 1; s.delivered += 1
        self.outbox.append({"seq": self._seq, "sub": s.sub_id, "af": s.af_id, "event": kind,
                            "time": round(t, 3), "object": self._pseudonym(tr.tid, t),
                            "class": tr.label, "x": self._coarse(tr.x[0]), "y": self._coarse(tr.x[1]),
                            "latency_ms": None if t_sensed is None else round((t - t_sensed) * 1e3, 1)})

    def _emit_exit(self, s, t, tid):
        if s.delivered >= s.quota:
            return
        self._seq += 1; s.delivered += 1
        self.outbox.append({"seq": self._seq, "sub": s.sub_id, "af": s.af_id, "event": "zone_exit",
                            "time": round(t, 3), "object": self._pseudonym(tid, t)})

    def dump(self):
        return json.dumps(self.outbox, indent=1)
