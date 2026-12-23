"""Packs end-to-end server -- the proxy over real HTTP, packs on, on testnet.

    uv run --extra server python scripts/packs_e2e_server.py [--port 8787] [--config-dir DIR]
    uv run --extra server python scripts/packs_e2e_server.py --mint [...]
    uv run python scripts/packs_e2e_server.py --pay "<pay_uri>" [--config-dir DIR]

The counterpart to x402_e2e_server.py for prepaid value (docs/PACKS.md), and
the step after packs_testnet_rehearsal.py: that one drives the proxy in-process;
this one serves it so the compiled Inkternity client can call it and a phone
can pay it.

**Two ways to run it, and they differ in who can pay.**

Default -- for the real HEAVYMETA app on the practice network. The proxy
accepts Centre's testnet USDC, which is the dollar the app holds there
(heavymeta lib/core/network.dart). The payee is generated and given its
trustline here. The phone is yours: it needs testnet USDC, exactly as it
would need real USDC on mainnet. The codes carry net=testnet, and the app
refuses a code for the other network.

--mint -- for building the client with no phone. Mints its own "USDC" and a
throwaway account holding 100 of it, written to <config-dir>/phone.json. The
real app cannot pay this proxy (it does not trust this issuer); instead

    --pay "<pay_uri>"

pays a code from that throwaway account, standing in for the scan.

Either way the install key is written to <config-dir>/inkternity_dev_keys.json.
It is NOT funded and has no account on the network: an install that buys value
only signs requests. RunPod is faked, as in the x402 server, so a warm window
can start without a GPU. Nothing here touches mainnet.

When ready it writes <config-dir>/e2e_ready.json and serves until Ctrl-C.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import parse_qs

import httpx
from stellar_sdk import Asset, Keypair, Network, Server, TransactionBuilder

HORIZON = "https://horizon-testnet.stellar.org"
#: Centre's testnet USDC -- the issuer the HEAVYMETA app uses on testnet. Not
#: the mainnet issuer (see x402_testnet_real_usdc.py for how that was checked).
TESTNET_USDC_ISSUER = "GBBD47IF6LWK7P7MDEVSCWR7DPUWV3NY3DTQEVFL4NAT4AQH3ZLLFLA5"
API_KEY = "e2e-key-long-enough-0123456789"

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--port", type=int, default=8787)
parser.add_argument("--config-dir", type=Path, default=Path(os.getcwd()) / "_packs_e2e")
parser.add_argument("--mint", action="store_true",
                    help="mint a test dollar and a throwaway payer instead of using Centre's")
parser.add_argument("--pay", metavar="PAY_URI",
                    help="pay an hvym: code from the --mint payer, then exit")
args = parser.parse_args()
CONFIG_DIR: Path = args.config_dir
CONFIG_DIR.mkdir(parents=True, exist_ok=True)


def log(m):
    print(m, flush=True)


def fund(pub):
    for _ in range(3):
        if httpx.get(f"https://friendbot.stellar.org?addr={pub}", timeout=40).status_code < 400:
            return True
        time.sleep(3)
    return False


def submit(server, kp, build):
    src = server.load_account(kp.public_key)
    b = TransactionBuilder(src, network_passphrase=Network.TESTNET_NETWORK_PASSPHRASE, base_fee=200)
    build(b)
    tx = b.set_timeout(90).build()
    tx.sign(kp)
    return server.submit_transaction(tx)


server = Server(HORIZON)

# ----------------------------------------------------------------- --pay mode
if args.pay:
    phone_file = CONFIG_DIR / "phone.json"
    if not phone_file.exists():
        sys.exit(f"{phone_file} not found: --pay only works against a server started with --mint")
    saved = json.loads(phone_file.read_text())
    scheme, _, query = args.pay.partition("?")
    fields = {k: v[0] for k, v in parse_qs(query).items()}
    if scheme != "hvym:pay" or not fields.get("to") or not fields.get("memo"):
        sys.exit("not an hvym:pay code with a payee and a memo")
    if fields.get("net") != "testnet":
        sys.exit(f"this code is for {fields.get('net')!r}; refusing, as the app would")
    amount = fields.get("amount") or "5"
    phone = Keypair.from_secret(saved["secret"])
    asset = Asset("USDC", saved["issuer"])
    done = submit(server, phone, lambda b: b.add_text_memo(fields["memo"]).append_payment_op(
        destination=fields["to"], asset=asset, amount=amount))
    log(f"paid {amount} test USDC, memo {fields['memo']}: {'ok' if done.get('successful') else 'FAILED'}")
    log(f"https://stellar.expert/explorer/testnet/tx/{done['hash']}")
    sys.exit(0 if done.get("successful") else 1)

# --------------------------------------------------------------- serve mode
payee = Keypair.random()
install = Keypair.random()
log("=== payee (the co-op's receiving account)")
if not fund(payee.public_key):
    sys.exit("friendbot failed")
log(f"  {payee.public_key}")

ready = {"port": args.port, "api_key": API_KEY, "payee": payee.public_key,
         "install": install.public_key, "network": "testnet"}

if args.mint:
    log("=== --mint: our own test dollar and a throwaway payer holding 100 of it")
    issuer, phone = Keypair.random(), Keypair.random()
    for name, kp in (("issuer", issuer), ("phone", phone)):
        if not fund(kp.public_key):
            sys.exit(f"friendbot failed for {name}")
        log(f"  {name:6} {kp.public_key}")
    USDC = Asset("USDC", issuer.public_key)
    submit(server, phone, lambda b: b.append_change_trust_op(asset=USDC))
    submit(server, issuer, lambda b: b.append_payment_op(
        destination=phone.public_key, asset=USDC, amount="100"))
    (CONFIG_DIR / "phone.json").write_text(json.dumps(
        {"public": phone.public_key, "secret": phone.secret, "issuer": issuer.public_key}, indent=2))
    ready.update(mode="mint", issuer=issuer.public_key, phone=phone.public_key)
else:
    log("=== Centre's testnet USDC: pay from the HEAVYMETA app on the practice network")
    USDC = Asset("USDC", TESTNET_USDC_ISSUER)
    (CONFIG_DIR / "phone.json").unlink(missing_ok=True)
    ready.update(mode="centre", issuer=TESTNET_USDC_ISSUER)

submit(server, payee, lambda b: b.append_change_trust_op(asset=USDC))
log("  payee can receive it")

log("=== the install key the app signs with (no account, no funds)")
devkeys = CONFIG_DIR / "inkternity_dev_keys.json"
devkeys.write_text(json.dumps({"app_pub": install.public_key, "app_secret": install.secret}, indent=2))
log(f"  {devkeys}")

log("=== configuring the proxy: testnet, payment ENFORCED, packs ON, fake RunPod")
db = CONFIG_DIR / "e2e_billing.sqlite"
for stale in (db, Path(f"{db}-wal"), Path(f"{db}-shm")):
    stale.unlink(missing_ok=True)
os.environ.update(
    HVYM_API_KEY=API_KEY,
    RUNPOD_API_KEY="fake-not-used",
    RUNPOD_ENDPOINT_ID="ep-fake",
    HVYM_REQUIRE_SIGNED_IDENTITY="true",
    HVYM_REQUIRE_PAYMENT="true",
    HVYM_STELLAR_NETWORK="testnet",
    HVYM_SETTLE_ASSET="USDC",
    HVYM_USDC_ISSUER=ready["issuer"],
    HVYM_PAYEE_ADDRESS=payee.public_key,
    HVYM_AI_WINDOW_S="900",
    HVYM_AI_PRICE_PER_MIN="0.05",
    HVYM_BILLING_DB=str(db),
    HVYM_PACKS_ENABLED="true",
)

from hvym_img_tools import proxy as proxy_mod   # noqa: E402
from hvym_img_tools.warm import WarmPool         # noqa: E402


async def fake_health(self, force=False):
    self._workers_ready = 1
    self._notify_warm()
    return 1


async def no_ping(self):
    return None


WarmPool._get_health = fake_health
WarmPool._ping = no_ping

app = proxy_mod.create_app()
(CONFIG_DIR / "e2e_ready.json").write_text(json.dumps(ready, indent=2))

log(f"=== serving on http://127.0.0.1:{args.port}  (config dir: {CONFIG_DIR})")
if args.mint:
    log('    to stand in for the phone:  --pay "<pay_uri from POST /packs/order>"')
import uvicorn   # noqa: E402
uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
