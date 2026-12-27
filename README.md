# hvym-img-tools

A suite of **self-hosted, AI-augmented image tools** for creative apps — served over a
clean HTTP contract (and CLIs) so a native app can call them without depending on any
third-party AI cloud. **Sovereign** (self-hostable, permissive licenses) and **modular**
(each capability is a self-contained *tool* that plugs into a shared core).

**First client:** [Inkternity](../infinipaint) (a C++ drawing app).
**First tool:** **reangle** — style-preserving camera-angle adjustment of a character
drawing (build a rough 3D proxy, re-project the artist's *original* linework, turn the
camera a little; the drawing is moved, never regenerated).

## Status

The cost-model gate is settled and the framework is built.

| | |
|---|---|
| **Reconstruction** | **0.114 s** (TripoSR) vs ~8–10 min for the prototype — ~340× end to end |
| **Request, warm** | **1.99 s** on the live serverless endpoint; **0.02 s** on a cache hit |
| **Cold start** | **~260 s** for a fresh worker to pull the 6.48 GB image (~48 s if the host has it) |
| **Cost** | **$0.00054/image** → ~$0.55/mo compute + $0.70/mo cache volume at 1,000 drawings |
| **Licensing** | **MIT end to end** — no CC-BY-NC anywhere |
| **Verdict** | 🟢 **GREEN** — see [`docs/BENCHMARK.md`](docs/BENCHMARK.md) |

## Quick start

```sh
uv sync --extra dev --extra server
uv run pytest                       # CPU-only, no GPU or weights needed
uv run hvym-img-serve               # http://localhost:8000/docs
```

```sh
# one drawing in, one textured .glb out
curl -X POST http://localhost:8000/tools/reangle \
     -H "X-API-Key: $HVYM_API_KEY" \
     -F image=@drawing.png -F mc_resolution=256 -o char.glb

uv run hvym-img reangle --in drawing.png --out char.glb   # same, locally
```

## Architecture

- **core** — FastAPI server, tool **registry** (auto-mounts tools at `POST /tools/{name}`),
  a shared **model cache** (warm GPU models once), image/3D utilities, input-hash result
  cache. Deliberately **CPU-importable**: neither torch nor FastAPI is imported at load.
- **tools/** — one package per capability implementing a small `Tool` interface. Adding a
  tool touches nothing else — it inherits the endpoint, OpenAPI, caching and a CLI for free.
- **one GPU container** serves every tool; deploy to RunPod serverless or a persistent box.

## Deployment

**Live:** endpoint `69j3vhp0el0wv0` (RTX 4090 / L4, EU-RO-1), images on
[GHCR](https://github.com/inviti8?tab=packages), result cache on a shared network volume
so it survives scale-to-zero.

Install the proxy on any Linux box with
[`scripts/install_proxy.sh`](scripts/install_proxy.sh) (see [`docs/DEPLOY.md`](docs/DEPLOY.md)).

RunPod Serverless (scale-to-zero) behind a small **authenticating proxy** that keeps the
RunPod key server-side — an account key grants full account access and must never ship in a
desktop client. The proxy mirrors the server's HTTP contract exactly, so client code is
identical either way. See [`docs/DEPLOY.md`](docs/DEPLOY.md) and
[`docs/AUTH.md`](docs/AUTH.md).

**Production is pay-to-play.** The proxy at `img.hvym.link` (0.5.0) enforces a signed
wallet identity and a paid warm window on every `/warm` and `/tools/*` call, and no longer
checks the shared `X-API-Key` — a client needs a funded Stellar wallet, not a secret from
us. See [`docs/X402_BILLING.md`](docs/X402_BILLING.md). The `X-API-Key` in the quick start
above is for a server you run yourself.

## Docs

| | |
|---|---|
| [`AGENTS.md`](AGENTS.md) | **start here** — onboarding, the `Tool` contract, how to add a tool |
| [`docs/BENCHMARK.md`](docs/BENCHMARK.md) | measured latency, cost model, the GREEN decision, and the gotchas |
| [`docs/CLIENT.md`](docs/CLIENT.md) | **integrating a client** — request/response, status codes, timeouts |
| [`docs/DEPLOY.md`](docs/DEPLOY.md) | images, serverless endpoint, proxy, cold start |
| [`docs/WARMING.md`](docs/WARMING.md) | the demo warm switch vs. the product's client lease, and what warm costs |
| [`docs/AUTH.md`](docs/AUTH.md) | the shared API key (retired on the live proxy, still the gate for a bare `core.server`), threat model |
| [`docs/X402_BILLING.md`](docs/X402_BILLING.md) | **live** — signed wallet identity + x402 pay-per-warm-window; the only gate on the production proxy |
| [`docs/PACKS.md`](docs/PACKS.md) | prepaid value bought from the HEAVYMETA app; a second way to a paid window. Off unless `HVYM_PACKS_ENABLED` is set |
| [`docs/tools/reangle.md`](docs/tools/reangle.md) | the reference tool |
| [`docs/tools/tts.md`](docs/tools/tts.md) | **live** — a line of dialog spoken by Chatterbox (voice cloning, 23 languages), for Keyternity |
| [`docs/tools/mesh.md`](docs/tools/mesh.md) | **live** on TRELLIS.2 with `detail` levels — sketch → 3D reference to draw over |
| [`docs/tools/inbetween.md`](docs/tools/inbetween.md) | endpoint up, not yet routed by the proxy — draft in-between frames from two key poses (ToonCrafter). **Licence question open, see its §3** |
| [`docs/tools/hallucinate.md`](docs/tools/hallucinate.md) | superseded by `mesh.md`; kept as the record of why generative texturing was rejected |

Reangle's authoritative pipeline spec lives in the client repo:
[`../infinipaint/docs/design/REANGLE_PIPELINE.md`](../infinipaint/docs/design/REANGLE_PIPELINE.md).

## Conventions

- Python via **`uv`** (never raw pip/python).
- Sovereign: self-hostable weights only; **document each tool's model licenses** (CC-BY-NC
  is demo-only, never a shipped default).
- Keep `core` generic and CPU-importable; heavy ML stays inside the tool.
