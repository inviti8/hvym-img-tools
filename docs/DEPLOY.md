# DEPLOY.md — serverless GPU + authenticating proxy

The shipped shape (**option C**): RunPod Serverless does the GPU work and scales to
zero; a small always-on proxy holds the RunPod key and authenticates Inkternity.

```
  Inkternity                proxy (no GPU)              RunPod Serverless
  ──────────                ──────────────              ─────────────────
  POST /tools/reangle  ──▶  X-API-Key check       ──▶   worker pulls job
  X-API-Key: <scoped>       base64 the image            matte → TripoSR →
                            RUNPOD_API_KEY stays        UV bake → .glb
  ◀── char.glb ─────────    server-side           ◀──   base64 out
                                                        scale-to-zero when idle
```

The diagram shows the shared-key gate. In production the gate is a signed wallet
identity plus a paid window, and the key is not checked (AUTH.md, X402_BILLING.md).

## Why the proxy is not optional

Calling RunPod Serverless directly means embedding a **RunPod API key** in the
desktop app. A RunPod *account* key can create pods, spend the balance and delete
resources — so a leaked one costs far more than a leaked scoped key, which can
only ask for a mesh. The proxy is what keeps that key off client machines.

It also **mirrors the direct server's HTTP contract exactly** — same
`POST /tools/{name}`, same multipart in, same binary out, same `X-Cache` and
`X-Tool-Version` headers. Inkternity's client code is therefore identical whether
it points at this proxy or at a persistent pod running `core.server`, so the
deployment can change later without touching the client.

Read [`AUTH.md`](AUTH.md) for the threat model — the scoped key is spend control
and a revocation lever, not an identity boundary.

## Images

| Image | Role | Contents |
|---|---|---|
| `docker/Dockerfile.mesh` | GPU worker — **`mesh` + `reangle`** | torch 2.6.0/cu124, TRELLIS.2 (CuMesh/FlexGEMM/o-voxel compiled in a build stage), isnet, **weights baked in except gated DINOv3 — the endpoint needs `HF_TOKEN`** |
| `docker/Dockerfile` | GPU worker — `reangle` on TripoSR, the **rollback target** | torch 2.8/cu128, TripoSR, torchmcubes, isnet |
| `docker/Dockerfile.tts` | GPU worker — **`tts`** | torch 2.6.0/cu124, Chatterbox 0.1.7 (English + multilingual), **weights baked in**, offline at run time |
| `docker/Dockerfile.inbetween` | GPU worker — **`inbetween`** | torch 2.4.1/cu124, ToonCrafter (pinned commit, one sampler patch), **weights baked in as half-precision safetensors**, offline at run time |
| `docker/Dockerfile.proxy` | proxy | fastapi + httpx only — no torch, no CUDA |

Since reangle 0.3.0 the TRELLIS image serves **both** tools and the TripoSR image
exists to roll back to (it pins `HVYM_REANGLE_BACKBONE=triposr`, which its build
asserts — an image that defaults to weights it does not carry starts fine and
fails every request).

The GPU image is multi-stage: CUDA `devel` compiles `torchmcubes`, then the wheel
is copied into a `python:3.10-slim` runtime, so **nvcc never ships**. torch's pip
wheels bundle their own CUDA libs, so the runtime needs only the host driver.

Weights (isnet ~176 MB, TripoSR ~1.7 GB) are **baked in**. Downloading them on a
cold worker would add ~1.9 GB before the first job — exactly what FlashBoot exists
to avoid.

### Build-time assertions

The build fails rather than shipping a subtly broken image if:

- `onnxruntime-gpu` lacks `CUDAExecutionProvider` — `rembg` (a TripoSR import)
  drags in **CPU onnxruntime**, which shadows the GPU build and silently makes the
  matte **6.4 s instead of 0.03 s**, with no error
- `torchmcubes` will not import
- the isnet download is truncated
- `reangle` fails to register
- (proxy) anything makes it import `torch`

## Build and push

**Build in CI, not on a workstation.** The GPU image is ~7-8 GB and pulls ~5 GB
of torch/CUDA wheels; a runner sits on the same network as GHCR, so the push is
effectively free, whereas a local build moves that volume twice over whatever
uplink the developer has.

```sh
gh workflow run images.yml -f tag=0.1.0        # .github/workflows/images.yml
gh run watch $(gh run list --workflow=images.yml --limit 1 --json databaseId -q '.[0].databaseId')
```

### Locally: the proxy, and nothing else

Local Docker is for the small, fast things — spinning up the proxy, checking an
nginx change. **The model images are not among them.**

```sh
docker build -f docker/Dockerfile.proxy -t hvym-img-proxy:0.1.0 .   # ~270 MB, fine
```

**Never build `Dockerfile` or `Dockerfile.mesh` on a workstation.** They are
6.5–8 GB each and the BuildKit cache behind them is larger than the images.
Measured, on a machine with a small C: — three *failed* mesh builds left
**14.8 GB of build cache and a 26 GB VHDX**, and Windows does not return that
space when the cache is pruned: `docker builder prune` frees it only *inside*
the virtual disk, which then has to be compacted from an elevated shell
(`scripts/compact_docker_disk.ps1`). The disk cost outlives the build, and it
is not obvious until the machine is full.

The uplink makes it worse, not just the disk. Two consecutive local mesh builds
died on interrupted wheel downloads — cudnn at 331/665 MB, cublas at 77/363 MB
— which is the failure mode `images.yml` was written to avoid. `PIP_RESUME_RETRIES`
in `Dockerfile.mesh` now softens it, but a runner on GHCR's own network does not
have the problem at all.

To reproduce a GPU build failure, dispatch CI against your branch rather than
building locally — the runner has the disk and the bandwidth:

```sh
gh workflow run images.yml --ref my-branch -f tag=0.5.0-probe -f only=mesh
```

### Which GPUs each image may run on

**This is not a preference — it is a hard constraint, and the two images differ.**
Each compiles CUDA kernels for a fixed architecture list; a card outside that list
fails at *runtime* with "no kernel image is available for execution on the device".
The build says nothing, so getting this wrong looks like a working deploy.

| Image | Built for | GPU pools it may be given | Verified |
|---|---|---|---|
| `hvym-img-mesh` (**mesh + reangle**) | torch 2.6.0/cu124, max **sm_90**, **24 GB minimum** (18.4 GB peak) | `ADA_24`, `AMPERE_24`, `AMPERE_80` | 4090 yes; A100 placement only |
| `hvym-img-tts` (**tts**) | torch 2.6.0/cu124, max **sm_90** | `ADA_24`, `AMPERE_24`, `AMPERE_16` | not yet deployed (docs/tools/tts.md §5) |
| `hvym-img-inbetween` (**inbetween**) | torch 2.4.1/cu124, max **sm_90**, 13.9 GB peak | `ADA_24`, `AMPERE_24` | 4090 yes, on a pod with the image's recipe; the image itself not yet deployed (docs/tools/inbetween.md §5) |
| `hvym-img-tools` (reangle on TripoSR) | `8.0;8.6;8.9;9.0;12.0+PTX` (torch 2.8/cu128) | `ADA_24`, `AMPERE_24`, `ADA_32_PRO`, `AMPERE_80`, `BLACKWELL_96`, `HOPPER_141` | **yes** — a job pinned to `ADA_32_PRO` ran on an RTX 5090 (sm_120), 45.5 s, HTTP 200 |

**Never give the mesh endpoint a Blackwell pool** (`ADA_32_PRO`, `BLACKWELL_96`,
`BLACKWELL_180`). Its torch/kaolin/spconv pins top out at sm_90, and 2.4.1+cu124 is
the exact combination TRELLIS was evaluated against — moving it fights the whole
constraint set (`docker/Dockerfile.mesh` explains why). The reangle image has no such
pin, which is why only it was widened.

Why it matters: the narrow original list (`8.6;8.9`) left both endpoints on two GPU
pools in EU-RO-1, and RunPod throttled us for **~9 minutes** waiting on them — a cold
mesh request measured 547 s wall for 8.7 s of actual work.

**Routing reangle at the TRELLIS endpoint costs it the wider pool.** `spconv`
publishes no cu128 build and CUDA 12.6 has no sm_120 codegen, so TRELLIS cannot
follow the reangle image onto Blackwell. That is the real price of the 0.3.0
backbone swap, and it is the strongest argument for rolling back if throttling
bites harder than TripoSR's torn geometry did.

### Rolling reangle back to TripoSR

One command. The TripoSR endpoint stays live and untouched precisely for this:

```sh
scripts/set_tool_endpoint.sh --remove reangle   # back to RUNPOD_ENDPOINT_ID
scripts/set_tool_endpoint.sh --list             # confirm
```

No rebuild, no client change, and it restores the wider GPU pool at the same time.
Rolling forward again is `set_tool_endpoint.sh reangle <trellis-endpoint-id>`.

Two finer-grained levers exist for a worker whose image carries *both* backbones
(neither shipped image does): `HVYM_REANGLE_BACKBONE=triposr` on the endpoint, or
`backbone=triposr` per request. Both are covered by tests so they do not rot.

## RunPod Serverless endpoint

Create it against the GPU image with:

| Setting | Value | Why |
|---|---|---|
| Container image | `<registry>/hvym-img-tools:0.1.0` | |
| Container start command | *(default)* → `serverless` | entrypoint's default mode |
| GPU tier | 24 GB | peak VRAM measured at **4.44 GB** — no need to pay for 48 GB |
| Max workers | start at 1–2 | one request per drawing; scale later |
| Idle timeout | 5–10 s | scale-to-zero is the whole point |
| FlashBoot | on | mitigates cold start |
| `HVYM_CACHE_DIR` | a network volume | otherwise the cache dies with the worker |

**The result cache is per-worker unless you mount shared storage.** Cache keys are
`sha256(image + params)`, so a network volume lets a second worker serve a drawing
the first one already built. Without it, every cold worker starts cold-cached and
the "instant re-request" property is lost.

## Installing on a server

One script, meant for a box that is already running something else:

```sh
curl -fsSL https://raw.githubusercontent.com/inviti8/hvym-img-tools/main/scripts/install_proxy.sh -o install_proxy.sh
less install_proxy.sh          # read it before running anything as root
sudo bash install_proxy.sh
```

It prompts for the RunPod key (hidden), the endpoint ID, and generates the
scoped client key. Re-running upgrades in place; `--status` and `--uninstall`
do what they say.

What it deliberately does **not** do is touch your web-server config. On a host
with another live service, a bad edit plus a reload takes that service down, so
the installer prints an nginx/Caddy snippet for you to paste instead. Re-print
it any time with `--print-proxy-conf`.

Other properties worth knowing:

- Secrets are written to `/etc/hvym-img-tools/proxy.env` (0600) and passed with
  `--env-file`, so they stay out of shell history and out of `ps`.
- It binds `127.0.0.1` only — nothing is exposed until you front it with TLS.
- It refuses to report success unless `/healthz` reports auth enabled **and** an
  unauthenticated request actually gets a 401. A misconfigured open proxy fails
  the install rather than quietly serving.
- Docker is detected, never installed: adding a container runtime to a box
  running production is a decision to make deliberately.


## Running the proxy

```sh
docker run -d --restart=unless-stopped -p 127.0.0.1:8080:8080   --memory=512m --memory-reservation=256m --cpus=0.5   -e HVYM_API_KEY="$(python -m hvym_img_tools.core.auth)"   -e RUNPOD_API_KEY=...      `# never leaves the server`   -e RUNPOD_ENDPOINT_ID=...    -e HVYM_MAX_UPLOAD_MB=8 -e HVYM_PROXY_TIMEOUT=600   -v hvym-img-billing:/data  `# paid windows; see below`   ghcr.io/inviti8/hvym-img-proxy:0.1.0
```

**Mount `/data` even before billing is on.** It holds the paid-window store
(`docs/X402_BILLING.md` §3). The container is *replaced* on every upgrade, so a
window an artist paid for that lived on the container filesystem would vanish
with it — a refund request, caused by a missing flag. `install_proxy.sh` and
`update_proxy.sh` both attach it; only a hand-rolled `docker run` can forget it.

### Turning the meter on

Both switches ship `false`. In that state the proxy verifies whatever wallet
signatures arrive, logs what it *would* have refused, and serves every request
exactly as it does today — which is how you find out whether real clients are
signing before anything starts failing.

| Env | Flip when |
|---|---|
| `HVYM_REQUIRE_SIGNED_IDENTITY=true` | the logs show signed requests and no rejections |
| `HVYM_REQUIRE_PAYMENT=true` | after the above, and after a **testnet** rehearsal |

The second refuses to start without `HVYM_PAYEE_ADDRESS` (and `HVYM_USDC_ISSUER`
while the asset is USDC). That is deliberate: a `402` challenge naming no payee
is one nobody can satisfy, and it would read to the artist as a client bug.
`/healthz` reports both as booleans (`signed_identity`, `payment`) so you can see
which half is live without reading the env file. Full knob list: X402_BILLING.md §5.

### RunPod's management API is v2

`scripts/deploy_runpod.py` and `scripts/warm.py` speak REST **v2**
(`api.runpod.io/v2`). v1 (`rest.runpod.io`) was retired and no longer resolves.
The job API the proxy calls (`api.runpod.ai/v2/{id}/run|runsync|status|health`)
is a different host and did not change.

**`workers.max = 0` pauses an endpoint.** RunPod then refuses every job with
`409 ENDPOINT_PAUSED` while the proxy stays healthy and keeps quoting a price —
all three endpoints were found in that state on 2026-12-20. `warm.py status`
now says so.

### Updating

```sh
curl -fsSL https://raw.githubusercontent.com/inviti8/hvym-img-tools/main/scripts/update_proxy.sh -o update_proxy.sh
sudo bash update_proxy.sh              # to the pinned default tag
sudo bash update_proxy.sh 0.1.2        # or a specific one
sudo bash update_proxy.sh --status
sudo bash update_proxy.sh --rollback
```

**Pin a version; do not deploy `:latest`.** Both are published, and `latest`
works, but it is a moving target — the next build silently changes what runs on
the box. The updater warns if you pass it.

Rollback records the image's **digest**, not the tag it was started with. That
distinction matters precisely for moving tags: rolling back "to
`ghcr.io/...:latest`" would restart whatever `latest` points at *now*, reporting
success while changing nothing.

Configuration in `/etc/hvym-img-tools/proxy.env` is reused untouched, so keys and
the endpoint id survive an update and are never re-prompted. nginx is not touched
either — same container name, same `127.0.0.1:8080`.

The ordering is the safety: the new image is **pulled before anything is
stopped**, so a failed or slow pull cannot leave the box with no proxy. After the
swap the new container must answer `/healthz`, report a gate (`auth: true`, or
`signed_identity: true` once the shared key is retired), **and** reject
an unauthenticated request; if any of those fail it puts the previous image back
by itself. `tests/update_proxy_test.sh` exercises all of that, rollbacks included.

### Pointing a tool at its own endpoint

Tools run on separate serverless endpoints (`docs/tools/mesh.md`). The proxy
resolves `RUNPOD_ENDPOINT_ID_<TOOL>` first and falls back to
`RUNPOD_ENDPOINT_ID`, so a single-endpoint deployment keeps working untouched.

```sh
curl -fsSL https://raw.githubusercontent.com/inviti8/hvym-img-tools/main/scripts/set_tool_endpoint.sh -o set_tool_endpoint.sh
sudo bash set_tool_endpoint.sh mesh <endpoint-id>
sudo bash set_tool_endpoint.sh --list
sudo bash set_tool_endpoint.sh --remove mesh
```

Deliberately separate from `update_proxy.sh`: that changes which **image**
runs, this changes **configuration**. Conflating them would mean you could not
correct a wrong endpoint id without also pulling a new image.

It backs up `proxy.env` before editing (that file holds the RunPod key),
rewrites through a temp file, and restores the backup if the proxy fails to
restart or come back healthy. `tests/set_tool_endpoint_test.sh` covers all of
that, including that the key survives every failure path.

**Per-tool routing needs proxy 0.3.0 or later.** On an older image the variable
is simply ignored and every tool goes to the default endpoint — the script warns
when it sees that.

### Measured footprint

`ghcr.io/inviti8/hvym-img-proxy:0.1.0`, real image, real uploads:

| State | Memory | CPU |
|---|---|---|
| Idle | **38-42 MiB** | 0.3 % |
| One real drawing (556 KB) | 44 MiB peak | - |
| **Six concurrent real drawings** | **74 MiB** | 1.8 % |
| One 8 MB upload | 104 MiB peak | - |
| One 30 MB upload (near the 32 MB default cap) | **280 MiB peak** | - |

**Peak scales at roughly 8x the upload size.** The proxy buffers the whole file,
base64-encodes it (1.33x), and the JSON serialisation and httpx both take copies.
That multiplier - not idle usage - is what sizing must survive.

RSS is *sticky* after a large upload (it sat at ~165 MiB before settling back to
~74 MiB), so budget against the high-water mark rather than the idle figure.

**`HVYM_MAX_UPLOAD_MB` is the load-bearing knob.** It defaults to 32, which
allows a 280 MiB spike per concurrent request. Character drawings are ~556 KB,
so **8 gives ~14x headroom and caps the spike near 105 MiB**. Lower it before
worrying about anything else.

## Co-hosting on a shared VPS

A 2 vCPU / 4 GiB box already running another service has ample room: expect
**~75 MiB steady** and well under 1 % of one core. The proxy is I/O-bound - it
spends nearly all its time awaiting RunPod, not computing.

Check what the neighbour actually leaves free first:

```sh
free -m; docker stats --no-stream
```

Give it a hard ceiling so it can never starve the neighbour. With `--memory=512m`
a runaway proxy is OOM-killed and restarted by `--restart=unless-stopped`, which
is the correct failure mode on a shared box - the other service keeps running.

Bind to `127.0.0.1:8080` (as above) so only the local reverse proxy can reach it.

### Reverse-proxy settings that will otherwise break it

If the box already terminates TLS for the other project, reuse that proxy rather
than adding a second. Two defaults will break this service:

- **`client_max_body_size` defaults to 1 MB in nginx** - every upload fails with
  413. Set it to match `HVYM_MAX_UPLOAD_MB`.
- **`proxy_read_timeout` defaults to 60 s in nginx** - this kills *every cold
  start*, which runs up to ~260 s (BENCHMARK.md 6b). Set 300 s or more.

```nginx
# A catch-all, not a location per route: the service keeps gaining paths
# (/warm, then /warm/price and /warm/pay), and a per-route list fails by
# silently 404-ing the new one on the day it matters. The path must also
# reach the app UNCHANGED -- signed requests bind to the path the app sees.
location / {
    proxy_pass http://127.0.0.1:8080;
    client_max_body_size 8m;
    proxy_read_timeout 300s;
    proxy_send_timeout 300s;
}
```

```caddy
img.example.com {
    reverse_proxy 127.0.0.1:8080 {
        transport http { read_timeout 300s }
    }
    request_body { max_size 8MB }
}
```

Caddy gets a certificate automatically; with nginx use certbot. **TLS is not
optional** - over plain HTTP the scoped key is cleartext on the wire.


Then Inkternity talks only to the proxy:

```sh
curl -X POST https://proxy.example.com/tools/reangle \
     -H "X-API-Key: $SCOPED_KEY" \
     -F image=@drawing.png -F mc_resolution=256 -o char.glb
```

**Put TLS in front of the proxy.** Over plain HTTP the scoped key is cleartext on
the wire.

## Cold start

**Measured on the live endpoint: ~260 s (4.4 min) onto a host that does not yet
have the image; ~48 s onto one that does.** Model load is only 13.7 s of that —
the rest is pulling 6.48 GB, of which a single torch+CUDA layer is 3.96 GB.
FlashBoot does not help the first pull onto a given host. See BENCHMARK.md §6b.

This is the sharpest edge of the deployment. A demo that opens with a 4-minute
wait reads as broken, so pick a mitigation deliberately:

| Mitigation | Cost | Effect |
|---|---|---|
| FlashBoot | free | already on; helps repeat starts, not the first pull |
| Weights baked in | free | already done; saves ~1.9 GB *after* the pull |
| `HVYM_PROXY_TIMEOUT=600` | free | rides it out instead of failing (default) |
| Warm the endpoint before a demo | ~$1.12/h while on | `scripts/warm.py on` — see [WARMING.md](WARMING.md) |
| Shrink the image | effort | the 3.96 GB torch layer is where the time goes |
| `workersMin=1` | **~$24/mo** | removes it entirely, gives up scale-to-zero |

`workersMin=1` costs roughly 40× the compute bill at 1,000 drawings/month, so it
buys latency, not economy — reach for it only if a demo genuinely cannot tolerate
the first call. `scripts/warm.py` wraps exactly that as an operator switch.

**Warming is designed differently for the demo than for the product**, because a
switch a client holds fails expensively while one an operator holds does not.
[WARMING.md](WARMING.md) covers both and why they diverge.

**A queued job is not a failed one.** `/runsync` caps at ~90 s server-side and
then returns the job still `IN_QUEUE`; the proxy polls `/status/{id}` from there.
Any client written against RunPod directly must do the same, or every
scale-from-zero request will look like a 502.

## Other modes of the same image

The entrypoint picks a role at run time, so one artifact covers every deployment:

```sh
docker run --gpus all -p 8000:8000 -e HVYM_API_KEY=... IMAGE serve   # persistent pod
docker run --gpus all IMAGE cli reangle --in a.png --out a.glb       # one-off
docker run --gpus all -it IMAGE bash                                  # debug
```

`serve` is option B from the design discussion: no proxy needed since the scoped
key is checked directly, but it bills continuously (~$250–540/mo) instead of
~$0.55/mo at 1,000 drawings.

## Operational checks

- `GET /healthz` on the proxy — open, reports `runpod_configured`, never echoes keys
- Worker logs show `warmed models: {...}` at startup; if a request instead pays the
  ~15 s load, warm-up is broken
- Worker logs show `front view: ... IoU=0.77` per request; a sharp drop means the
  mesh no longer matches the artist's silhouette
- `X-Cache: HIT` should dominate in normal use — one call per drawing
