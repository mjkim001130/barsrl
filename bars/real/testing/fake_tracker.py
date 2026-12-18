"""Fake object_state_tracker for the mock tests: sends the tracker's UDP JSON at 30 Hz.

    python -m bars.real.testing.fake_tracker [--port 50120] [--reset-port 50121] [--rate 0.3] [--goal 0.6] [--stale-after 0]

ready=False until a 'reset' arrives (after 5 frames it is ready, q = dp = 0). Then q ramps at --rate (units/s) up to
--goal (so the runner's success logic can trigger); --stale-after N: body_ok goes False N frames after ready.
"""
import argparse
import json
import socket
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=50120)
    ap.add_argument("--reset-port", type=int, default=50121)
    ap.add_argument("--rate", type=float, default=0.3)
    ap.add_argument("--goal", type=float, default=0.6)
    ap.add_argument("--stale-after", type=int, default=0)
    a = ap.parse_args()
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("0.0.0.0", a.reset_port))
    rx.setblocking(False)
    ready, q, k_ready, k = False, 0.0, None, 0
    t0 = time.perf_counter()
    while True:
        try:
            if rx.recv(64).strip() == b"reset":
                ready, q, k_ready = False, 0.0, k
        except BlockingIOError:
            pass
        if k_ready is not None and not ready and k - k_ready >= 5:
            ready = True
        if ready:
            q = min(q + a.rate / 30.0, a.goal)
        ok = ready and not (a.stale_after and k_ready is not None and k - k_ready > 5 + a.stale_after)
        s = dict(t=time.time(), q=q, dp_o=[0.0, 0.0, 0.0], dtheta_o=0.0, v_o=[0.0, 0.0, 0.0], ready=ready,
                 body_ok=ok, part_ok=ok)
        tx.sendto(json.dumps(s).encode(), (a.host, a.port))
        k += 1
        time.sleep(max(0.0, t0 + k / 30.0 - time.perf_counter()))


if __name__ == "__main__":
    main()
