#!/usr/bin/env python3
"""Bench log for SAKER: command latency and motor response to the 30 deg assist.

  record   python bench_log.py record --sender PORT --receiver PORT [--out FILE]
           Saves every line from both boards to a CSV (host_time_s, board, line).
           While it runs, type a command and Enter: "s START" goes to the sender,
           "r m" to the receiver, "q" stops. Close the Arduino Serial Monitor first.
  plot     python bench_log.py plot FILE [FILE ...] [--out DIR]
           Prints the latency table and writes latency_summary.csv,
           latency_per_command.csv, motor_response.png (300 dpi), motor_summary.csv.
           FILE can also be text pasted from a serial monitor (one boot of each
           board per paste). Each recorded CSV file, and each board reset inside
           one, is a separate session with its own clock fit.
  selftest python bench_log.py selftest [--out DIR]
           Builds a synthetic log (clock drift, micros() wrap, a dropped first send,
           a MAC failure, a lost ACK, garbled lines), plots it and checks the numbers.

Tagged lines (firmware in SAKER_Sender/Radio.h and SAKER_Motor_Receiver):
  sender    LAT,seq,code,tries,ack,sample_us,event_us,send1_us,cb1_us,cb1_ok,dlv_try,
                dlv_send_us,dlv_cb_us,ack_us,sends,send_fails,retries,drop
  receiver  RXLAT,seq,code,dup,result,rx_us,handle_us,reply_us,frame_us,frame_deg,fast
            MOT,t_us,cmd_deg,pos_deg,vel_dps,current_A,iq_A,status
            MOTSTAT,requests,good_frames,bad_frames      CFG,name,value

The two boards have separate micros() clocks. They are tied together per command
the way NTP does it, from the four times of a command answered on its first try:
send (sender), receive and reply (receiver), ACK (sender). A straight-line fit of
that offset over the session absorbs crystal drift, so retried commands get an
end-to-end time too. A board reset restarts micros() and the seq numbers, so a new
session starts at each recorded file, at each boot banner, and wherever micros()
stops following the laptop clock.
"""
import argparse
import csv
import math
import pathlib
import queue
import re
import sys
import threading
import time

import numpy as np

SENDER_BAUD = 921600
RECEIVER_BAUD = 115200
WRAP = 2 ** 32
CMD_ASSIST, CMD_STOP = 1, 2
TAG = re.compile(r"\b(RXLAT|LAT|MOTSTAT|MOT|CFG),")
FIELDS = {"LAT": 18, "RXLAT": 11, "MOT": 8, "MOTSTAT": 4, "CFG": 3}
BOARD_OF = {"LAT": "S", "RXLAT": "R", "MOT": "R", "MOTSTAT": "R"}
CLOCK_FIELD = {"LAT": 6, "RXLAT": 4, "MOT": 0}  # index of a micros() value in the parsed values
BOOT = re.compile(r"=== SAKER motor receiver|Sender MAC: ")  # first lines after a reset


# ---------------------------------------------------------------------------
# record

def record(args):
    try:
        import serial  # pyserial, only needed here
    except ImportError:
        sys.exit("record needs pyserial:  pip install pyserial")

    def open_port(path, baud):
        s = serial.Serial()
        s.port, s.baudrate, s.timeout = path, baud, 0.1
        s.dtr = s.rts = False  # try not to reset the ESP32 when the port opens
        s.open()
        return s

    ports = {}
    if args.sender:
        ports["S"] = open_port(args.sender, args.sender_baud)
    if args.receiver:
        ports["R"] = open_port(args.receiver, args.receiver_baud)
    if not ports:
        sys.exit("give --sender and/or --receiver")
    out = pathlib.Path(args.out or time.strftime("bench_%Y%m%d_%H%M%S.csv"))
    lines = queue.Queue()
    stop = threading.Event()

    def reader(board, port):
        buf = b""
        while not stop.is_set():
            try:
                buf += port.read(4096)
            except serial.SerialException as e:
                lines.put((time.time(), board, f"#PORT ERROR {e}"))
                return
            *done, buf = buf.split(b"\n")
            now = time.time()
            for raw in done:
                text = raw.decode("ascii", "replace").strip()
                if text:
                    lines.put((now, board, text))

    def keyboard():
        for typed in sys.stdin:
            typed = typed.strip()
            if typed.lower() == "q":
                break
            board, _, text = typed.partition(" ")
            board = board.upper()
            if board in ports and text:
                ports[board].write((text + "\n").encode())
                lines.put((time.time(), board, f"#SENT {text}"))
            else:
                print('  type "s <command>" for the sender, "r <key>" for the receiver, q to stop')
        stop.set()

    for board, port in ports.items():
        threading.Thread(target=reader, args=(board, port), daemon=True).start()
    threading.Thread(target=keyboard, daemon=True).start()
    print(f"Recording to {out}.  s <cmd> -> sender, r <key> -> receiver, q = stop")
    counts = {"MOT": 0}
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["host_time_s", "board", "line"])
        last_flush = time.time()
        try:
            while not stop.is_set():
                try:
                    t, board, text = lines.get(timeout=0.2)
                except queue.Empty:
                    continue
                w.writerow([f"{t:.4f}", board, text])
                if text.startswith("MOT,"):
                    counts["MOT"] += 1
                    if counts["MOT"] % 250 == 0:
                        print(f"  {counts['MOT']} MOT lines")
                else:
                    print(f"{board}| {text}")
                if t - last_flush > 1:
                    f.flush()
                    last_flush = t
        except KeyboardInterrupt:
            pass
    stop.set()
    for port in ports.values():
        port.close()
    print(f"Saved {out}.  Next:  python bench_log.py plot {out}")


# ---------------------------------------------------------------------------
# parsing

def read_log(paths):
    """Returns [(session, host_time or None, board, tag, fields)] and the count of garbled
    tagged lines. Pasted text is all session 0; recorded CSV files get sessions 1, 2, ..."""
    rows, garbled, session = [], 0, 0
    for path in paths:
        with open(path, newline="", errors="replace") as f:
            text = f.read()
        if text.startswith("host_time_s,board,line"):
            items = []
            for r in csv.DictReader(text.splitlines()):
                try:  # the last row can be cut off if the recorder was killed
                    items.append((float(r["host_time_s"]), r["board"], r["line"] or ""))
                except (TypeError, ValueError):
                    garbled += 1
            session += 1
        else:  # pasted serial-monitor text
            items = [(None, None, line) for line in text.splitlines()]
        last = {}  # board -> (host time, micros) of its latest timed line
        for host, board, line in items:
            if host is not None and BOOT.search(line):
                session, last = session + 1, {}
                continue
            m = TAG.search(line)
            if not m:
                continue
            tag = m.group(1)
            fields = line[m.start():].strip().split(",")
            if len(fields) != FIELDS[tag]:
                garbled += 1
                continue
            try:
                vals = [float(x) for x in fields[2:]] if tag == "CFG" else [float(x) for x in fields[1:]]
            except ValueError:
                garbled += 1
                continue
            if tag != "CFG" and not all(math.isfinite(v) or tag == "MOT" for v in vals):
                garbled += 1
                continue
            board = board or BOARD_OF.get(tag, "?")
            if host is not None and tag in CLOCK_FIELD:  # reset without a banner in the log
                us = vals[CLOCK_FIELD[tag]]
                if board in last:
                    h0, us0 = last[board]
                    if abs(rel(us, us0 + (host - h0) * 1e6)) > 5e6:
                        session, last = session + 1, {}
                last[board] = (host, us)
            rows.append((session if host is not None else 0, host, board, tag,
                         fields[:2] + vals if tag == "CFG" else vals))
    return rows, garbled


class Unwrapper:
    """Turns a 32-bit micros() value into a running 64-bit count (one per board)."""

    def __init__(self):
        self.last = None

    def __call__(self, v):
        v = int(v)
        if self.last is None:
            self.last = v
            return v
        u = v + WRAP * round((self.last - v) / WRAP)
        self.last = u
        return u


def rel(v, anchor):
    """Signed difference v - anchor of two micros() values, wrap-safe (us)."""
    return ((int(v) - int(anchor) + WRAP // 2) % WRAP) - WRAP // 2


def parse(rows):
    clocks = {}  # (session, board) -> Unwrapper
    lat, rxlat, mot, motstat, cfg = [], [], [], [], []
    for sess, host, board, tag, v in rows:
        sw = clocks.setdefault((sess, "S"), Unwrapper())
        rw = clocks.setdefault((sess, "R"), Unwrapper())
        if tag == "LAT":
            (seq, code, tries, ack, sample, event, send1, cb1, cb1_ok, dlv, dlv_send, dlv_cb,
             ack_us, sends, fails, retries, drop) = v
            a = sw(send1)  # anchor: first send
            r = lambda x: a + rel(x, send1) if x else None
            lat.append(dict(sess=sess, host=host, seq=int(seq), code=int(code), tries=int(tries), ack=int(ack),
                            sample=r(sample), event=r(event), send1=a, cb1=r(cb1) if cb1_ok == 1 else None,
                            cb1_ok=int(cb1_ok), dlv_try=int(dlv), dlv_send=r(dlv_send), dlv_cb=r(dlv_cb),
                            ack_us=r(ack_us), sends=int(sends), send_fails=int(fails),
                            retries=int(retries), drop=int(drop)))
        elif tag == "RXLAT":
            seq, code, dup, result, rx, handle, reply, frame, frame_deg, fast = v
            a = rw(rx)
            rxlat.append(dict(sess=sess, host=host, seq=int(seq), code=int(code), dup=int(dup), result=int(result),
                              rx=a, handle=a + rel(handle, rx), reply=a + rel(reply, rx),
                              frame=a + rel(frame, rx) if frame else None, frame_deg=frame_deg,
                              fast=int(fast), used=False))
        elif tag == "MOT":
            t, cmd, pos, vel, cur, iq, status = v
            mot.append((rw(t), cmd, pos, vel, cur, iq, status, sess))
        elif tag == "MOTSTAT":
            motstat.append(v)
        elif tag == "CFG":
            cfg.append((host, board, v[1], int(v[2])))
    return lat, rxlat, np.array(mot, dtype=float).reshape(-1, 8), motstat, cfg


def match(lat, rxlat):
    """Pairs each sender command with the receiver's first-arrival line (same seq and code)."""
    for c in lat:
        best = None
        for r in rxlat:
            if (r["used"] or r["dup"] or r["sess"] != c["sess"] or r["seq"] != c["seq"]
                    or r["code"] != c["code"]):
                continue
            gap = abs(r["host"] - c["host"]) if r["host"] is not None and c["host"] is not None else 0
            if gap < 10 and (best is None or gap < best[0]):
                best = (gap, r)
        c["rx"] = best[1] if best else None
        if best:
            best[1]["used"] = True


# ---------------------------------------------------------------------------
# latency

def latency(lat, rxlat):
    match(lat, rxlat)
    # Clock offset (receiver - sender, us) from commands answered on their first try,
    # fitted separately for each session (a board reset restarts its clock).
    pts = {}
    for c in lat:
        r = c["rx"]
        if r and c["tries"] == 1 and c["cb1_ok"] == 1 and c["ack"] >= 0 and c["ack_us"]:
            off = ((r["rx"] - c["send1"]) + (r["reply"] - c["ack_us"])) / 2
            one_way = ((c["ack_us"] - c["send1"]) - (r["reply"] - r["rx"])) / 2
            pts.setdefault(c["sess"], []).append((c["send1"], off))
            c["one_way"] = one_way
    fits, resids = {}, []
    for sess, p in pts.items():
        x, y = np.array(p).T
        f = np.polyfit(x - x[0], y, 1) if len(p) >= 3 and np.ptp(x) > 1e6 else np.array([0.0, np.median(y)])
        fits[sess] = (f, x[0])
        resids += list(y - np.polyval(f, x - x[0]))
    fit = np.mean([f for f, _ in fits.values()], axis=0) if fits else None  # for the printout
    resid = float(np.std(resids)) if len(resids) > 2 else 0.0
    offset = lambda sess, s: float(np.polyval(fits[sess][0], s - fits[sess][1]))
    per = []
    for c in lat:
        r = c["rx"]
        d = dict(session=c["sess"], seq=c["seq"], code=c["code"], tries=c["tries"], ack=c["ack"], dlv_try=c["dlv_try"],
                 drop=c["drop"], trigger="gait" if c["sample"] else "test/stop",
                 fast=r["fast"] if r else "", retried=int(c["tries"] > 1 or c["dlv_try"] != 1))
        ms = lambda a, b: (a - b) / 1000 if a is not None and b is not None else None
        d["imu_fsm"] = ms(c["event"], c["sample"])
        d["fsm_send"] = ms(c["send1"], c["event"])
        d["send_cb"] = ms(c["cb1"], c["send1"])
        d["one_way"] = c.get("one_way", 0) / 1000 if "one_way" in c else None
        d["rtt"] = ms(c["ack_us"], c["dlv_send"]) if c["tries"] == 1 else None
        if r:
            d["rx_handle"] = ms(r["handle"], r["rx"])
            d["handle_frame"] = ms(r["frame"], r["handle"])
            if c["sess"] in fits and r["frame"]:
                frame_s = r["frame"] - offset(c["sess"], c["send1"])  # receiver frame time, sender clock
                d["send_frame"] = (frame_s - c["send1"]) / 1000
                d["e2e"] = (frame_s - c["sample"]) / 1000 if c["sample"] else None
            if r["frame"] and c["dlv_send"] and c["dlv_cb"] and c["sample"]:  # clock-free bounds
                d["e2e_lo"] = ms(c["dlv_send"], c["sample"]) + ms(r["frame"], r["rx"])
                d["e2e_hi"] = ms(c["dlv_cb"], c["sample"]) + ms(r["frame"], r["rx"])
        per.append(d)
    return per, fit, resid, sum(len(p) for p in pts.values())


STAGES = [
    ("imu_fsm", "IMU read start -> FSM heel strike"),
    ("fsm_send", "FSM event -> esp_now_send"),
    ("send_cb", "esp_now_send -> MAC ACK callback (try 1)"),
    ("one_way", "one-way radio (NTP estimate)"),
    ("rtt", "app round trip send -> ACK (1 try)"),
    ("rx_handle", "RX callback -> handlePacket"),
    ("handle_frame", "handlePacket -> first motor UART frame"),
    ("send_frame", "first send -> motor UART frame"),
    ("e2e", "END-TO-END IMU sample -> motor UART frame"),
]


def stats(vals):
    v = np.array([x for x in vals if x is not None], dtype=float)
    if not len(v):
        return 0, None, None, None
    return len(v), float(np.median(v)), float(np.percentile(v, 95)), float(v.max())


def summary_rows(per):
    out = []
    assists = [d for d in per if d["code"] == CMD_ASSIST]
    groups = [
        ("default start, first try", lambda d: d["fast"] == 0 and not d["retried"]),
        ("fast start, first try", lambda d: d["fast"] == 1 and not d["retried"]),
        ("after a lost packet / ACK", lambda d: d["retried"]),
    ]
    for gname, keep in groups:
        sel = [d for d in assists if keep(d)]
        for key, label in STAGES:
            n, med, p95, mx = stats(d.get(key) for d in sel)
            if n:
                out.append(dict(group=gname, stage=label, n=n, median_ms=med, p95_ms=p95, max_ms=mx))
    return out


def counters(lat, rxlat, per, garbled, motstat, cfg):
    last = {c["sess"]: c for c in lat}.values()  # session totals are in each session's last LAT
    total = lambda k: sum(c[k] for c in last)
    assists = [c for c in lat if c["code"] == CMD_ASSIST]
    c = {
        "commands logged (sender)": len(lat),
        "ASSIST commands": len(assists),
        "  ACK ok / busy / rejected": "{} / {} / {}".format(*(sum(x["ack"] == k for x in assists) for k in (0, 2, 1))),
        "  never ACKed / replaced": "{} / {}".format(sum(x["ack"] == -1 for x in assists),
                                                    sum(x["ack"] == -2 for x in assists)),
        "  needed >1 try": sum(x["tries"] > 1 for x in assists),
        "  first try dropped on purpose (DROP)": sum(x["drop"] and x["cb1_ok"] == -1 for x in assists),
        "  first try MAC failure": sum(x["cb1_ok"] == 0 for x in assists),
        "receiver duplicates (lost ACK)": sum(r["dup"] for r in rxlat),
        "commands with no receiver line": sum(1 for x in lat if x.get("rx") is None),
        "session: esp_now sends / MAC failures / app retries":
            f"{total('sends')} / {total('send_fails')} / {total('retries')}",
        "garbled tagged lines skipped": garbled,
    }
    if motstat:  # one MOTSTAT per r m1 ... r m0 window
        req, good, bad = np.sum(motstat, axis=0)
        c["motor polls: requests / replies / bad frames"] = f"{int(req)} / {int(good)} / {int(bad)}"
    return c


def print_table(rows, counts, fit, resid, npts):
    print("\nLatency (ms)")
    w = max(len(r["stage"]) for r in rows) if rows else 10
    group = None
    for r in rows:
        if r["group"] != group:
            group = r["group"]
            print(f"\n  [{group}]")
            print(f"  {'stage':<{w}}  {'n':>4}  {'median':>7}  {'p95':>7}  {'max':>7}")
        print(f"  {r['stage']:<{w}}  {r['n']:>4}  {r['median_ms']:7.2f}  {r['p95_ms']:7.2f}  {r['max_ms']:7.2f}")
    if fit is not None:
        print(f"\n  clock fit from {npts} commands: drift {fit[0] * 1e6:+.1f} ppm, residual {resid:.0f} us")
    print("\nCounts")
    for k, v in counts.items():
        print(f"  {k:<52} {v}")


# ---------------------------------------------------------------------------
# motor response

def motor_response(rxlat, mot, out_dir):
    starts = [r for r in rxlat if r["code"] == CMD_ASSIST and r["result"] == 0 and not r["dup"] and r["frame"]]
    if not len(mot) or not starts:
        print("\nNo MOT lines around an ASSIST: skipping the motor figure (press r m before the assists).")
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, MUTED, BLUE = "#191919", "#666666", "#257de0"
    fig, axes = plt.subplots(3, 1, figsize=(7, 7.5), sharex=True)
    summary = []
    for r in starts:
        t0 = r["handle"]  # trajectory starts when the receiver handles the command
        m = mot[(mot[:, 7] == r["sess"]) & (mot[:, 0] >= t0 - 0.3e6) & (mot[:, 0] <= t0 + 3.6e6)]
        m = m[np.isfinite(m[:, 1]) & np.isfinite(m[:, 2])]
        if len(m) < 20:
            continue
        t = (m[:, 0] - t0) / 1e6
        cmd, pos, vel, cur = m[:, 1], m[:, 2], m[:, 3], m[:, 4]
        cmd_vel = np.gradient(cmd, t)
        pos_vel = np.gradient(pos, t)
        axes[0].plot(t, cmd, color=INK, lw=1, ls="--", alpha=0.6)
        axes[0].plot(t, pos, color=BLUE, lw=1.2, alpha=0.55)
        axes[1].plot(t, cmd_vel, color=INK, lw=1, ls="--", alpha=0.6)
        axes[1].plot(t, vel, color=BLUE, lw=1.2, alpha=0.55)
        axes[2].plot(t, cur, color=BLUE, lw=1.2, alpha=0.55)
        # Lag: shift of the commanded path that best matches the measured one.
        lags = np.arange(0, 0.301, 0.002)
        err = [np.sqrt(np.mean((pos - np.interp(t - L, t, cmd)) ** 2)) for L in lags]
        k = int(np.argmin(err))
        peak = lambda x: float(x[np.argmax(np.abs(x))])
        summary.append(dict(seq=r["seq"], fast=r["fast"], peak_cmd_deg=peak(cmd), peak_pos_deg=peak(pos),
                            rms_err_deg=float(np.sqrt(np.mean((pos - cmd) ** 2))),
                            best_lag_ms=float(lags[k] * 1000), rms_err_after_lag_deg=float(err[k]),
                            peak_cmd_vel_dps=peak(cmd_vel), peak_vel_dps=peak(vel),
                            peak_dpos_dt_dps=peak(pos_vel), peak_current_A=peak(cur)))
    if not summary:
        print("\nToo few MOT samples around the assists: skipping the motor figure.")
        plt.close(fig)
        return []
    n = len(summary)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=INK, ls="--", lw=1, label="commanded"),
               Line2D([], [], color=BLUE, lw=1.5, label=f"measured ({n} assists)")]
    axes[0].legend(handles=handles, frameon=False, loc="lower right", fontsize=9)
    for ax, label in zip(axes, ["angle (deg)", "velocity (deg/s)", "current (A)"]):
        ax.set_ylabel(label, color=INK)
        ax.grid(True, color="#e6e6e6", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.axvline(0, color=MUTED, lw=0.8, ls=":")
    axes[2].set_xlabel("time since the receiver handled the ASSIST (s)", color=INK)
    axes[0].set_title("AK10-9 response to the 30 deg minimum-jerk assist (1.5 s out, 1.5 s back)",
                      fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    png = out_dir / "motor_response.png"
    fig.savefig(png, dpi=300)
    plt.close(fig)
    write_csv(out_dir / "motor_summary.csv", summary)
    print(f"\nMotor response ({n} assists), medians:")
    for k in ("peak_cmd_deg", "peak_pos_deg", "rms_err_deg", "best_lag_ms", "rms_err_after_lag_deg",
              "peak_vel_dps", "peak_dpos_dt_dps", "peak_current_A"):
        print(f"  {k:<24} {np.median([s[k] for s in summary]):8.2f}")
    ratio = np.median([abs(s["peak_vel_dps"] / s["peak_dpos_dt_dps"]) for s in summary if s["peak_dpos_dt_dps"]])
    print(f"  driver speed / d(pos)/dt  {ratio:8.2f}   (about 1 if the ERPM -> deg/s scaling is right)")
    print(f"Saved {png}")
    return summary


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


def plot(paths, out_dir):
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, garbled = read_log(paths)
    lat, rxlat, mot, motstat, cfg = parse(rows)
    per, fit, resid, npts = latency(lat, rxlat)
    table = summary_rows(per)
    counts = counters(lat, rxlat, per, garbled, motstat, cfg)
    print_table(table, counts, fit, resid, npts)
    write_csv(out_dir / "latency_summary.csv", table)
    write_csv(out_dir / "latency_per_command.csv", per)
    with open(out_dir / "latency_counts.csv", "w", newline="") as f:
        csv.writer(f).writerows([["count", "value"]] + [[k.strip(), v] for k, v in counts.items()])
    motor = motor_response(rxlat, mot, out_dir)
    print(f"\nCSV files in {out_dir}")
    return per, table, motor, counts


# ---------------------------------------------------------------------------
# selftest: synthetic session with known answers

def minimum_jerk(x):
    x = np.clip(x, 0, 1)
    return x ** 3 * (10 + x * (6 * x - 15))


def synth(path, seed=1):
    rng = np.random.default_rng(seed)
    S0, R0 = WRAP - 20_000_000, 1_500_000_000  # sender micros() wraps 20 s in
    s_clock = lambda t: int(round(S0 + t * 1e6 * (1 + 25e-6))) % WRAP
    r_clock = lambda t: int(round(R0 + t * 1e6 * (1 - 15e-6))) % WRAP
    lines, truth = [], {}
    add = lambda t, board, text: lines.append((t + 0.002 + rng.uniform(0, 0.004), board, text))
    seq, sends, fails, retries = 100, 0, 0, 0
    fast, drop = 0, 0
    tm = np.arange(0, 70, 0.02) + 0.010  # motor polls, halfway between 20 ms frames
    cmd_trace = np.zeros_like(tm)
    add(0.5, "R", "CFG,mot,1")
    for i in range(16):
        t_hs = 2.0 + 3.6 * i
        if i == 8:
            fast = 1
            add(t_hs - 1, "R", "CFG,fast,1")
        if i == 12:
            fast, drop = 0, 1
            add(t_hs - 1, "R", "CFG,fast,0")
            add(t_hs - 1, "S", "CFG,drop,1")
        if i == 13:
            drop = 0
        seq += 7
        gait = i != 15  # last one is a TEST command (no IMU sample)
        sample = t_hs
        event = sample + 0.00325
        send1 = event + 0.00004
        one_way = 0.00085 + rng.uniform(0, 0.0003)
        tries_send = [send1]
        cb_ok = [1]
        lost_ack = i == 5
        if drop:
            cb_ok = [-1]
        if i == 3:
            cb_ok = [0]  # MAC failure on try 1
            fails += 1
        if cb_ok[0] != 1 or lost_ack:
            tries_send.append(send1 + 0.150 + rng.uniform(0, 0.001))
            cb_ok.append(1)
            retries += 1
        sends += sum(1 for k in cb_ok if k != -1)
        dlv = next(k for k, ok in enumerate(cb_ok) if ok == 1)
        rx = tries_send[dlv] + one_way
        handle = rx + rng.uniform(0.00005, 0.0011)
        reply = handle + 0.00003
        if fast:
            frame = handle + 0.00008
            reply += 0.0001
        else:
            frame = handle + rng.uniform(0.0003, 0.0205)
        ack = (tries_send[-1] + one_way + 0.0006 + one_way) if lost_ack else reply + one_way
        cb = [s + 0.0012 for s in tries_send]
        truth[seq] = dict(e2e=(frame - sample) * 1000 if gait else None, frame=frame)
        su = lambda t: s_clock(t)
        lines_lat = ("LAT,{},1,{},0,{},{},{},{},{},{},{},{},{},{},{},{},{}".format(
            seq, len(tries_send), su(sample) if gait else 0, su(event) if gait else 0, su(send1),
            su(cb[0]) if cb_ok[0] != -1 else 0, cb_ok[0], dlv + 1, su(tries_send[dlv]), su(cb[dlv]),
            su(ack), sends, fails, retries, drop))
        add(ack, "S", lines_lat)
        add(handle, "R", "RXLAT,{},1,0,0,{},{},{},{},{:.3f},{}".format(
            seq, r_clock(rx), r_clock(handle), r_clock(reply), r_clock(frame), 0.0, fast))
        if lost_ack:  # the resend arrives as a duplicate and is only ACKed
            rx2 = tries_send[1] + one_way
            add(rx2 + 0.001, "R", "RXLAT,{},1,1,0,{},{},{},0,0.000,{}".format(
                seq, r_clock(rx2), r_clock(rx2 + 0.0005), r_clock(rx2 + 0.0006), fast))
        # commanded path: 20 ms frames of the min-jerk out-and-back, -30 deg
        tick0 = frame
        for j, t in enumerate(tm):
            if tick0 <= t <= tick0 + 3.1:
                k = np.floor((t - tick0) / 0.02) * 0.02 + tick0  # latest frame time
                x = k - handle
                cmd_trace[j] = -30 * (minimum_jerk(x / 1.5) if x < 1.5 else 1 - minimum_jerk((x - 1.5) / 1.5))
    # measured: first-order lag (40 ms) + 15 ms dead time, plus noise
    pos = np.zeros_like(cmd_trace)
    delayed = np.interp(tm - 0.015, tm, cmd_trace)
    for j in range(1, len(tm)):
        pos[j] = pos[j - 1] + (delayed[j] - pos[j - 1]) * (0.02 / 0.04)
    pos += rng.normal(0, 0.05, len(pos))
    vel = np.gradient(pos, tm) + rng.normal(0, 2, len(pos))
    acc = np.gradient(np.gradient(pos, tm), tm)
    cur = 0.004 * acc + rng.normal(0, 0.05, len(pos))
    for j, t in enumerate(tm):
        add(t, "R", f"MOT,{r_clock(t)},{cmd_trace[j]:.2f},{pos[j]:.2f},{vel[j]:.1f},{cur[j]:.2f},{cur[j]:.2f},0")
    # garbled lines: truncated, bad number, binary noise, cut mid-line
    add(10.001, "R", "MOT,123456,-1.2")
    add(10.003, "R", "MOT,12x456,-1.2,-1.1,0.0,0.1,0.1,0")
    add(10.005, "R", "\x00\xff\x13MOT,,,")
    add(10.007, "S", "LAT,1,1,1,0,5,")
    add(20.0, "R", f"MOTSTAT,{len(tm) + 3},{len(tm)},3")  # 3 broken UART frames dropped on the board
    lines.sort(key=lambda x: x[0])
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["host_time_s", "board", "line"])
        for t, b, text in lines:
            w.writerow([f"{1.7e9 + t:.4f}", b, text])
    return truth


def selftest(out_dir):
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "synthetic_bench.csv"
    truth = synth(path)
    per, table, motor, counts = plot([path], out_dir)
    worst = 0
    for d in per:
        t = truth[d["seq"]]
        if t["e2e"] is not None:
            assert d.get("e2e") is not None, f"no e2e for seq {d['seq']}"
            worst = max(worst, abs(d["e2e"] - t["e2e"]))
            assert d["e2e_lo"] - 0.05 <= d["e2e"] <= d["e2e_hi"] + 0.05, d
    assert worst < 0.3, f"end-to-end error {worst:.3f} ms"
    assert counts["garbled tagged lines skipped"] == 4, counts
    assert counts["  needed >1 try"] == 3 and counts["receiver duplicates (lost ACK)"] == 1, counts
    assert len(motor) == 16 and all(25 < abs(m["peak_pos_deg"]) < 31 for m in motor), motor
    print(f"\nSELFTEST OK: worst end-to-end error vs ground truth {worst * 1000:.0f} us "
          f"(wrap, drift, retries and garbled lines included)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("record")
    r.add_argument("--sender", help="sender USB port, e.g. /dev/cu.usbserial-0001")
    r.add_argument("--receiver", help="receiver USB port")
    r.add_argument("--out", help="CSV file (default bench_<date>_<time>.csv)")
    r.add_argument("--sender-baud", type=int, default=SENDER_BAUD)
    r.add_argument("--receiver-baud", type=int, default=RECEIVER_BAUD)
    pl = sub.add_parser("plot")
    pl.add_argument("files", nargs="+")
    pl.add_argument("--out", default="results/bench")
    st = sub.add_parser("selftest")
    st.add_argument("--out", default="results/bench_selftest")
    a = p.parse_args()
    if a.mode == "record":
        record(a)
    elif a.mode == "plot":
        plot(a.files, a.out)
    else:
        selftest(a.out)


if __name__ == "__main__":
    main()
