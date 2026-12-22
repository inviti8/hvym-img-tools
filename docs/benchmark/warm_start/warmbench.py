import json, os, sys, time, threading, urllib.request
ROOT = r"D:/repos/hvym-img-tools"
KEY = [l.split("=",1)[1].strip() for l in open(ROOT + "/.env") if l.startswith("RUNPOD_API_KEY=")][0]
OUT = sys.argv[1]
H = {"Authorization": "Bearer " + KEY, "User-Agent": "hvym-img-tools-bench/1.0", "Content-Type": "application/json"}
def call(url, body=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, headers=H, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=40) as r: return json.loads(r.read())
    except Exception as e: return {"error": repr(e)[:200]}
lock = threading.Lock()
def log(rec):
    with lock:
        open(OUT, "a").write(json.dumps(rec) + "\n")
def run(name, eid, gaps):
    base = "https://api.runpod.ai/v2/" + eid
    for gap in gaps:
        time.sleep(gap)
        h = call(base + "/health").get("workers")
        t0 = time.time(); j = call(base + "/run", {"input": {"tool": "__warm__"}}); jid = j.get("id")
        rec = {"endpoint": name, "idle_gap_s": gap, "workers_before": h, "at": time.strftime("%H:%M:%S")}
        if not jid: rec["error"] = j; log(rec); continue
        seen_init = None
        while time.time() - t0 < 1200:
            time.sleep(3); s = call(base + "/status/" + jid)
            if s.get("status") in ("COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"):
                rec.update(status=s["status"], wall_s=round(time.time() - t0, 1), delay_s=round(s.get("delayTime", 0) / 1000, 1),
                           exec_ms=s.get("executionTime"), worker=s.get("workerId")); break
        else: rec["status"] = "GAVE_UP_1200s"
        log(rec)
gaps = [0, 30, 120, 300, 600, 1200]
ts = [threading.Thread(target=run, args=(n, e, gaps)) for n, e in (("mesh_trellis", "km99b7mrj2f85r"), ("reangle_triposr", "69j3vhp0el0wv0"))]
[t.start() for t in ts]; [t.join() for t in ts]
log({"done": True})
