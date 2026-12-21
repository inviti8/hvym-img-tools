# Warm-start benchmark — 2026-12-20

How long does an artist wait when the endpoint has been idle? One no-op job
(`{"tool": "__warm__"}`, ~0.3 s of work) was sent to each endpoint after a
deliberate idle gap, and the queue delay RunPod reported was recorded. The job
does nothing, so the delay *is* the start-up cost.

Raw records: `runs_2026-12-20.jsonl`. Script: `warmbench.py`.
Endpoints: EU-RO-1, RTX 4090 / L4, `idleTimeout` 10 s, FlashBoot on, max 1 worker.

| Idle gap before the job | reangle (TripoSR, `hvym-img-tools:0.2.2`) | mesh (TRELLIS, `hvym-img-mesh:0.4.0`) |
|---|---|---|
| 0 s (first job of the run) | 6.2 s | 55.8 s |
| 30 s | 1.3 s | 1.2 s |
| 2 min | 1.4 s | 1.6 s |
| 5 min | 14.8 s | **109.5 s** (a different worker) |
| 10 min | 1.6 s | 57.8 s |
| 20 min | 7.5 s | 57.8 s |

Earlier the same day, the first start after the endpoints had been paused for
months (image not on any host): reangle 172 s, mesh 267 s, TTS over 13 minutes.

## Reading

- **The image pull is not the recurring cost.** Once a host holds the image,
  TripoSR resumes in 1–15 s. FlashBoot is doing its job there.
- **TRELLIS pays about 57 s every time it has been idle more than a few
  minutes**, on the same worker, with the image already present. That is model
  load plus kernel warm-up (`Tool.warmup()`), not provisioning.
- **Landing on a different host doubles it** (109.5 s), and the scheduler decides
  that, not us.
- A worker stays resumable for at least 2 minutes after its 10 s idle timeout.
- `/health` worker counts did not predict the delay: "ready 1" preceded a 55.8 s
  wait. Do not build a client ETA on them.

One run, one evening, one data center: the shape is reliable, the exact seconds
are not.
