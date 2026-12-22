"""Create (or update) the RunPod Serverless endpoint.

    uv run python scripts/deploy_runpod.py --image ghcr.io/inviti8/hvym-img-tools:0.1.0

Reads RUNPOD_API_KEY from the environment or .env. Idempotent: re-running with
the same --name updates the existing endpoint rather than piling up duplicates.

Speaks RunPod's REST **v2** (`api.runpod.io/v2`). v1 (`rest.runpod.io`) was
retired and no longer resolves. Two things changed shape with it:

* **No template.** v2 carries the container settings (image, disk, env,
  registry) on the endpoint itself, so the template step is gone.
* **GPUs are chosen by pool, not by card.** `--gpu-pools` picks the pools and
  `--exclude-gpu-types` subtracts cards from them; there is no allowlist.

Private images need registry credentials (--registry-user/--registry-token).
Those are forwarded to RunPod, so prefer a token scoped to *read:packages only* —
never a broad-scoped one.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://api.runpod.io/v2"

#: v2 mounts a network volume here on every serverless worker, with no override.
VOLUME_MOUNT_PATH = "/runpod-volume"


def load_env() -> None:
    """Read .env without a dependency, so this runs anywhere."""
    path = Path(__file__).resolve().parent.parent / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def call(method: str, path: str, key: str, body: dict | None = None) -> object:
    req = urllib.request.Request(
        f"{API}{path}",
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        # A User-Agent is required: RunPod's firewall answers urllib's default with 403.
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "hvym-img-tools-deploy/1.0"},
    )
    try:
        with urllib.request.urlopen(req) as resp:
            raw = resp.read().decode()
            return json.loads(raw) if raw else None
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode()[:1000]
        raise SystemExit(f"RunPod API {method} {path} failed ({exc.code}):\n{detail}") from exc


def list_all(path: str, field: str, key: str) -> list:
    """Walk a v2 list endpoint. Every one is cursor-paged, so a name lookup that
    read only the first page would create a duplicate once the account grew."""
    items: list = []
    cursor = None
    while True:
        query = f"?cursor={urllib.parse.quote(cursor)}" if cursor else ""
        page = call("GET", f"{path}{query}", key) or {}
        items.extend(page.get(field) or [])
        paging = page.get("pagination") or {}
        cursor = paging.get("nextCursor")
        if not paging.get("hasNextPage") or not cursor:
            return items


def find_by_name(items, name):
    for item in items or []:
        if item.get("name") == name:
            return item
    return None


def main() -> int:
    load_env()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", required=True, help="container image, e.g. ghcr.io/u/r:tag")
    ap.add_argument("--name", default="hvym-img-tools", help="endpoint name")
    ap.add_argument("--gpu-pools", default="ADA_24,AMPERE_24",
                    help="comma-separated serverless pool IDs (GET /v2/catalog/gpus). Peak "
                         "VRAM measured at 4.44GB so 24GB is plenty. Must be available in "
                         "--data-center-ids, or workers never schedule.")
    ap.add_argument("--exclude-gpu-types", default="NVIDIA RTX A5000,NVIDIA GeForce RTX 3090",
                    help="comma-separated cards to subtract from the pools. The default "
                         "leaves the RTX 4090 and L4, which is what v1's --gpu-types named. "
                         "Each must belong to one of --gpu-pools or RunPod rejects it.")
    ap.add_argument("--data-center-ids", default="EU-RO-1",
                    help="a network volume exists in exactly one data center, so the "
                         "endpoint must be pinned to the same one")
    ap.add_argument("--workers-min", type=int, default=0, help="0 = scale to zero")
    ap.add_argument("--workers-max", type=int, default=1,
                    help="1 by default. 0 PAUSES the endpoint: RunPod refuses every job "
                         "with ENDPOINT_PAUSED until it is raised again. With 2, a warm-lease request was measured "
                         "being dispatched to a second, throttled worker and sitting "
                         "IN_QUEUE for ~137s while a warm worker sat ready. One "
                         "worker keeps the lease and the request on the same box. "
                         "Raise it only when concurrent drawings actually need it.")
    ap.add_argument("--idle-timeout", type=int, default=10, help="seconds before a worker sleeps")
    ap.add_argument("--execution-timeout-ms", type=int, default=600_000)
    ap.add_argument("--container-disk-gb", type=int, default=30,
                    help="must hold the ~7-8GB image plus its writable layer; a disk "
                         "too small for the image stalls silently rather than erroring")
    ap.add_argument("--no-flashboot", action="store_true")
    ap.add_argument("--registry-user", default=os.environ.get("GHCR_USER", ""))
    ap.add_argument("--registry-token", default=os.environ.get("GHCR_TOKEN", ""),
                    help="use a read:packages-only token; omit if the image is public")
    ap.add_argument("--network-volume-id", default=os.environ.get("RUNPOD_NETWORK_VOLUME_ID", ""),
                    help="strongly recommended: without shared storage the result "
                         "cache dies with each worker")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if not key:
        raise SystemExit("RUNPOD_API_KEY is not set (put it in .env)")

    # 1. registry credentials (only for a private image)
    registry_auth_id = None
    if args.registry_token:
        auths = list_all("/registries", "registries", key)
        existing = find_by_name(auths, args.name)
        if existing:
            registry_auth_id = existing["id"]
            print(f"registry auth: reusing {registry_auth_id}")
        elif not args.dry_run:
            created = call("POST", "/registries", key, {
                "name": args.name,
                "username": args.registry_user,
                "password": args.registry_token,
            })
            registry_auth_id = created["id"]
            print(f"registry auth: created {registry_auth_id}")

    # 2. endpoint -- container settings live on it directly in v2
    env = {
        # Weights are baked into the image; these point at them.
        "HVYM_WARM_ON_STARTUP": "1",
        "HVYM_LOG_LEVEL": "INFO",
    }
    if args.network_volume_id:
        # The image defaults HVYM_CACHE_DIR to /cache, which lives in the
        # container's own writable layer and dies with the worker. Attaching a
        # volume without repointing the cache at it buys nothing. v2 always
        # mounts at /runpod-volume; the path is not configurable.
        env["HVYM_CACHE_DIR"] = f"{VOLUME_MOUNT_PATH}/cache"

    gpu = {"pools": [g.strip() for g in args.gpu_pools.split(",") if g.strip()], "count": 1}
    excluded = [g.strip() for g in args.exclude_gpu_types.split(",") if g.strip()]
    if excluded:
        gpu["excludedTypes"] = excluded

    endpoint_body = {
        "name": args.name,
        "type": "QUEUE",
        "image": args.image,
        "disk": args.container_disk_gb,
        "env": env,
        "gpu": gpu,
        "workers": {
            "min": args.workers_min,
            "max": args.workers_max,
            "idleTimeout": args.idle_timeout,
        },
        "scaling": {"type": "QUEUE_DELAY", "queueDelay": 4},
        "timeout": args.execution_timeout_ms,
        "flashboot": "OFF" if args.no_flashboot else "FLASHBOOT",
    }
    if registry_auth_id:
        endpoint_body["registry"] = registry_auth_id
    if args.data_center_ids:
        endpoint_body["dataCenterIds"] = [d.strip() for d in args.data_center_ids.split(",") if d.strip()]
    if args.network_volume_id:
        endpoint_body["mounts"] = {"network": [{"volumeId": args.network_volume_id}]}
        print(f"cache -> {env['HVYM_CACHE_DIR']} on volume {args.network_volume_id} "
              f"({args.data_center_ids})")
    else:
        print("WARNING: no --network-volume-id. The result cache is per-worker, so a "
              "cold worker starts cold-cached and re-requests are not free.")
    if args.workers_max < 1:
        print("WARNING: --workers-max 0 pauses the endpoint; it will refuse every job.")

    if args.dry_run:
        print("DRY RUN endpoint:", json.dumps(endpoint_body, indent=2))
        return 0

    existing_e = find_by_name(list_all("/serverless", "endpoints", key), args.name)
    if existing_e:
        endpoint_id = existing_e["id"]
        # `type` is fixed at create. `env` on PATCH REPLACES the endpoint's whole
        # environment, so anything set by hand on the endpoint is merged back in
        # rather than silently dropped -- ours win on a clash.
        patch_body = {k: v for k, v in endpoint_body.items() if k != "type"}
        patch_body["env"] = {**(existing_e.get("env") or {}), **env}
        call("PATCH", f"/serverless/{endpoint_id}", key, patch_body)
        print(f"endpoint: updated {endpoint_id} -> {args.image}")
    else:
        endpoint_id = call("POST", "/serverless", key, endpoint_body)["id"]
        print(f"endpoint: created {endpoint_id}")

    print()
    print(f"RUNPOD_ENDPOINT_ID={endpoint_id}")
    print(f"  runsync: https://api.runpod.ai/v2/{endpoint_id}/runsync")
    print("  point the proxy at it:")
    print(f"    RUNPOD_ENDPOINT_ID={endpoint_id} RUNPOD_API_KEY=... "
          "HVYM_API_KEY=... uv run hvym-img-proxy")
    return 0


if __name__ == "__main__":
    sys.exit(main())
