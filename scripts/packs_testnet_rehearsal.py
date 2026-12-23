"""Packs testnet rehearsal -- what the mocked tests cannot prove.

    uv run python scripts/packs_testnet_rehearsal.py

The companion to x402_testnet_rehearsal.py for prepaid value (docs/PACKS.md).
Not part of the pytest suite: it needs network, friendbot and a few minutes.
Run it before turning HVYM_PACKS_ENABLED on anywhere, and after any change to
the payment reader in hvym_img_tools/packs.py.

tests/test_packs.py fakes the payee's payment history, which covers every rule
and nothing about the wire. This runs the loop against real Stellar testnet
Horizon: order -> a payment from a *different* account carrying the reference
as MEMO_TEXT -> the proxy finds it by reading the payee's history -> value ->
a warm window. What only a real chain can show is what the payments endpoint
actually returns with join=transactions, for a plain payment and for both
kinds of path payment.

**Nothing here touches mainnet and no stored identity is read.** Every keypair
is generated in-process. The installs have no account on the network at all,
which is the point of packs: they only sign requests.

On-chain cases that must NOT become value, each a genuine successful payment
to the payee carrying a live reference or the right asset:

  * a lookalike "USDC" from another issuer        (noted in pack_uncredited)
  * lumens                                        (noted in pack_uncredited)
  * real test USDC with a memo nobody ordered     (ignored)
  * a pack payment presented to /warm/pay as an x402 payment (refused)
"""
from __future__ import annotations

import base64
import os
import sqlite3
import sys
import tempfile
import time
from decimal import Decimal
from pathlib import Path

import httpx
from nacl.signing import SigningKey
from stellar_sdk import Asset, Keypair, Network, Server, TransactionBuilder

HORIZON = "https://horizon-testnet.stellar.org"
SCRATCH = Path(tempfile.mkdtemp(prefix="packs-rehearsal-"))
PASS, FAIL = [], []


def step(msg):
    print(f"\n=== {msg}", flush=True)


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{(' -- ' + str(detail)) if detail else ''}",
          flush=True)


def fund(pub):
    for _ in range(3):
        r = httpx.get(f"https://friendbot.stellar.org?addr={pub}", timeout=40)
        if r.status_code < 400:
            return True
        time.sleep(3)
    return False


def b64u(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def sign_headers(kp: Keypair, method, path, tool="packs", lease_id=""):
    """Byte-for-byte what RequestSigner.cpp emits."""
    payload = (
        '{"i":"ai-request"'
        f',"lid":"{lease_id}"'
        f',"m":"{method}"'
        f',"n":"{os.urandom(16).hex()}"'
        f',"p":"{path}"'
        f',"t":{int(time.time())}'
        f',"tool":"{tool}"}}'
    )
    raw = payload.encode()
    sig = SigningKey(kp.raw_secret_key()).sign(raw).signature
    return {"X-Ink-Pubkey": kp.public_key, "X-Ink-Auth": f"{b64u(sig)}.{b64u(raw)}"}


def submit(server, kp, build):
    src = server.load_account(kp.public_key)
    builder = TransactionBuilder(
        src, network_passphrase=Network.TESTNET_NETWORK_PASSPHRASE, base_fee=200
    )
    build(builder)
    tx = builder.set_timeout(90).build()
    tx.sign(kp)
    return server.submit_transaction(tx)


def newest_record(payee_pub):
    """The payee's newest payment exactly as the reader asks for it."""
    body = httpx.get(
        f"{HORIZON}/accounts/{payee_pub}/payments?order=desc&limit=1&join=transactions",
        timeout=30,
    ).json()
    return body["_embedded"]["records"][0]


def show(record):
    for field in ("id", "paging_token", "type", "to", "from", "amount", "asset_type",
                  "asset_code", "asset_issuer", "source_asset_type", "source_amount",
                  "transaction_successful"):
        if field in record:
            print(f"  {field:24} {record.get(field)}", flush=True)
    tx = record.get("transaction") or {}
    print(f"  {'transaction.memo_type':24} {tx.get('memo_type')}", flush=True)
    print(f"  {'transaction.memo':24} {tx.get('memo')}", flush=True)


# --------------------------------------------------------------- chain setup
step("Generating throwaway keys")
install = Keypair.random()     # an Inkternity install: signs requests, owns nothing on-chain
install2 = Keypair.random()    # a second install, for the drain
phone = Keypair.random()       # the HEAVYMETA app's account: the one that pays
payee = Keypair.random()       # the co-op's receiving account
issuer = Keypair.random()      # our own testnet "USDC"
faker = Keypair.random()       # somebody else's "USDC"
for name, kp in (("install", install), ("install2", install2), ("phone", phone),
                 ("payee", payee), ("issuer", issuer), ("faker", faker)):
    print(f"  {name:9} {kp.public_key}", flush=True)

step("Funding the four that live on the network (the installs do not)")
for name, kp in (("phone", phone), ("payee", payee), ("issuer", issuer), ("faker", faker)):
    check(f"friendbot funded {name}", fund(kp.public_key))
if FAIL:
    sys.exit("friendbot failed; cannot continue")

server = Server(HORIZON)
USDC = Asset("USDC", issuer.public_key)
FAKE = Asset("USDC", faker.public_key)
XLM = Asset.native()

step("Trustlines, test USDC for the phone, and a market so path payments can convert")
submit(server, payee, lambda b: b.append_change_trust_op(asset=USDC)
       .append_change_trust_op(asset=FAKE))
submit(server, phone, lambda b: b.append_change_trust_op(asset=USDC))
submit(server, issuer, lambda b: b.append_payment_op(
    destination=phone.public_key, asset=USDC, amount="100"))
submit(server, issuer, lambda b: b.append_manage_sell_offer_op(
    selling=USDC, buying=XLM, amount="200", price="1"))
held = {
    (x.get("asset_code"), x.get("asset_issuer")): x["balance"]
    for x in server.accounts().account_id(phone.public_key).call()["balances"]
}
check("phone holds test USDC", held.get(("USDC", issuer.public_key)) is not None, held)

step("A payment that lands BEFORE any order exists")
submit(server, phone, lambda b: b.add_text_memo("before-packs").append_payment_op(
    destination=payee.public_key, asset=USDC, amount="1"))

# ------------------------------------------------------------------ the app
step("Starting the proxy: payment ENFORCED, packs ON, against testnet")
db = SCRATCH / "rehearsal.sqlite"
os.environ.update(
    HVYM_API_KEY="rehearsal-key-long-enough-01",
    RUNPOD_API_KEY="fake-not-used",
    RUNPOD_ENDPOINT_ID="ep-fake",
    HVYM_REQUIRE_SIGNED_IDENTITY="true",
    HVYM_REQUIRE_PAYMENT="true",
    HVYM_STELLAR_NETWORK="testnet",
    HVYM_SETTLE_ASSET="USDC",
    HVYM_USDC_ISSUER=issuer.public_key,
    HVYM_PAYEE_ADDRESS=payee.public_key,
    HVYM_AI_WINDOW_S="900",
    HVYM_AI_PRICE_PER_MIN="0.05",
    HVYM_BILLING_DB=str(db),
    HVYM_PACKS_ENABLED="true",
)

from fastapi.testclient import TestClient                       # noqa: E402
from hvym_img_tools import proxy as proxy_mod                   # noqa: E402
from hvym_img_tools.billing import Billing, BillingConfig, PaymentRequired  # noqa: E402
from hvym_img_tools.warm import WarmPool                        # noqa: E402


async def fake_health(self, force=False):
    """Stands in for RunPod only: reports a warm worker so settle-on-grant fires."""
    self._workers_ready = 1
    self._notify_warm()
    return 1


async def no_ping(self):
    return None


WarmPool._get_health = fake_health
WarmPool._ping = no_ping

client = TestClient(proxy_mod.create_app())
client.headers.update({"X-API-Key": "rehearsal-key-long-enough-01"})


def packs_get(kp, path):
    return client.get(path, headers=sign_headers(kp, "GET", path))


def new_order(kp):
    r = client.post("/packs/order", headers=sign_headers(kp, "POST", "/packs/order"))
    assert r.status_code == 200, r.text
    return r.json()


def wait_for(kp, want, what, tries=20):
    """Poll GET /packs/order the way the client will, until the balance shows."""
    body = {}
    for _ in range(tries):
        body = packs_get(kp, "/packs/order").json()
        if Decimal(body.get("balance", "0")) >= want:
            break
        time.sleep(4)                    # the proxy reads Horizon at most every 3 s
    check(what, Decimal(body.get("balance", "0")) == want, body.get("balance"))
    return body


check("healthz says packs are on", client.get("/healthz").json().get("packs") is True)

step("With no value: 402 that offers both ways to pay")
r = client.post("/warm", json={"tool": "reangle"},
                headers=sign_headers(install, "POST", "/warm", "reangle"))
check("unpaid acquire is 402", r.status_code == 402, r.status_code)
check("it still carries the x402 challenge", bool(r.json().get("x402", {}).get("memo")))
check("and says value can be added", r.json().get("packs") == {"available": True, "balance": "0"},
      r.json().get("packs"))

step("POST /packs/order")
order = new_order(install)
ref = order["ref"]
print(f"  ref/memo = {ref}", flush=True)
check("the ref fits a Stellar text memo", 0 < len(ref.encode()) <= 28, len(ref))
check("sizes offered are 1 / 2 / 5 / 10 / 25",
      [a["amount"] for a in order["amounts"]] == ["1", "2", "5", "10", "25"],
      [a["amount"] for a in order["amounts"]])
uri = order["amounts"][0]["pay_uri"]
print(f"  {uri}", flush=True)
check("the code names the payee, the memo and testnet",
      uri.startswith("hvym:pay?") and f"to={payee.public_key}" in uri
      and f"memo={ref}" in uri and "net=testnet" in uri and "amount=1" in uri)
status = packs_get(install, "/packs/order")
check("the poll says not paid yet", status.status_code == 200 and status.json()["paid"] is False,
      status.text[:200])
check("history from before the order credited nobody", status.json()["balance"] == "0")

step("The phone pays 5 test USDC with the ref as MEMO_TEXT")
resp = submit(server, phone, lambda b: b.add_text_memo(ref).append_payment_op(
    destination=payee.public_key, asset=USDC, amount="5"))
pack_tx = resp["hash"]
check("landed on-chain", resp.get("successful", False), pack_tx)
print(f"  https://stellar.expert/explorer/testnet/tx/{pack_tx}", flush=True)

step("What Horizon returns for it, as the reader asks")
rec = newest_record(payee.public_key)
show(rec)
check("every field the reader depends on is present", all(
    rec.get(f) is not None for f in ("id", "paging_token", "type", "to", "from", "amount",
                                     "asset_code", "asset_issuer")
) and (rec.get("transaction") or {}).get("memo") == ref)

step("The proxy finds it")
landed = wait_for(install, Decimal("5"), "balance is 5 after the poll")
check("the poll says paid", landed.get("paid") is True)
check("it reports the amount", [p["amount"] for p in landed.get("purchases", [])] == ["5"])
check("and never the payer", phone.public_key not in str(landed) and "payer" not in str(landed))

step("Value opens the tools")
r = client.post("/warm", json={"tool": "reangle"},
                headers=sign_headers(install, "POST", "/warm", "reangle"))
check("acquire with value is 200", r.status_code == 200, r.text[:200])
bal = packs_get(install, "/packs/balance").json()
check("one 60 s step was spent: 4.95 left", bal.get("balance") == "4.95", bal.get("balance"))
peek = Billing(BillingConfig.from_env())
paid_through, credit = peek.store.row(install.public_key)
check("the step started when the worker warmed", credit == 0.0 and 40 < paid_through - time.time() <= 60,
      (round(paid_through - time.time(), 1), credit))
peek.close()

step("A pack payment cannot also be claimed as an x402 payment")
ch = client.post("/warm", json={"tool": "reangle"},
                 headers=sign_headers(install2, "POST", "/warm", "reangle")).json().get("x402", {})
r = client.post("/warm/pay", json={"price_id": ch.get("price_id"), "tool": "reangle"},
                headers={**sign_headers(install2, "POST", "/warm/pay", "reangle"),
                         "X-Payment": pack_tx})
check("/warm/pay refuses the pack transaction", r.status_code != 200, (r.status_code, r.text[:120]))

step("Path payment, strict receive: the phone spends lumens, 10 test USDC arrive")
ref2 = new_order(install)["ref"]
check("a paid order is not reused", ref2 != ref)
resp = submit(server, phone, lambda b: b.add_text_memo(ref2).append_path_payment_strict_receive_op(
    destination=payee.public_key, send_asset=XLM, send_max="50",
    dest_asset=USDC, dest_amount="10", path=[]))
check("landed on-chain", resp.get("successful", False), resp["hash"])
rec = newest_record(payee.public_key)
show(rec)
check("type is path_payment_strict_receive", rec.get("type") == "path_payment_strict_receive")
check("amount/asset describe what ARRIVED", rec.get("amount") == "10.0000000"
      and rec.get("asset_code") == "USDC" and rec.get("asset_issuer") == issuer.public_key)
expected = Decimal("4.95") + Decimal(rec["amount"])
wait_for(install, expected, f"balance is {expected.normalize()} after it")

step("Path payment, strict send, against the same ref: both payments count")
resp = submit(server, phone, lambda b: b.add_text_memo(ref2).append_path_payment_strict_send_op(
    destination=payee.public_key, send_asset=XLM, send_amount="5",
    dest_asset=USDC, dest_min="1", path=[]))
check("landed on-chain", resp.get("successful", False), resp["hash"])
rec = newest_record(payee.public_key)
show(rec)
check("type is path_payment_strict_send", rec.get("type") == "path_payment_strict_send")
expected += Decimal(rec["amount"])
wait_for(install, expected, f"balance is {expected.normalize()} after it")

step("Three real payments that must NOT become value")
ref3 = new_order(install)["ref"]
submit(server, faker, lambda b: b.add_text_memo(ref3).append_payment_op(
    destination=payee.public_key, asset=FAKE, amount="25"))
submit(server, phone, lambda b: b.add_text_memo(ref3).append_payment_op(
    destination=payee.public_key, asset=XLM, amount="25"))
submit(server, phone, lambda b: b.add_text_memo("nobody-ordered").append_payment_op(
    destination=payee.public_key, asset=USDC, amount="25"))
time.sleep(4)
packs_get(install, "/packs/order")
time.sleep(4)
after = packs_get(install, "/packs/order").json()
check("balance did not move", Decimal(after["balance"]) == expected, after["balance"])
check("the order is still unpaid", after["paid"] is False and after["ref"] == ref3)
ro = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
noted = ro.execute("SELECT asset, amount, reason FROM pack_uncredited ORDER BY at, op_id").fetchall()
credited = ro.execute("SELECT COUNT(*) FROM pack_purchases").fetchone()[0]
ro.close()
check("the lookalike and the lumens were noted for a refund", sorted(a for a, _, _ in noted)
      == ["USDC", "native"], noted)
check("exactly three payments were ever credited", credited == 3, credited)

step("Draining a small balance to exactly zero (second install, 0.07 paid)")
ref4 = new_order(install2)["ref"]
submit(server, phone, lambda b: b.add_text_memo(ref4).append_payment_op(
    destination=payee.public_key, asset=USDC, amount="0.07"))
wait_for(install2, Decimal("0.07"), "an amount that is not a pack size is still credited")
# The proxy's clock is the wall clock, so the drain is driven through a second
# Billing on the same database whose clock this script can move.
offset = [0.0]
drain = Billing(BillingConfig.from_env(), clock=lambda: time.time() + offset[0])
pub2 = install2.public_key
t0 = time.time()
drain.require(pub2)
drain.on_warm([pub2])
first_through = drain.store.row(pub2)[0]
check("first step: 60 s for 5 cents", abs(first_through - t0 - 60) < 2 and
      drain.packs.store.balance(pub2) == 200_000, (round(first_through - t0, 2),))
offset[0] = first_through - 30 - time.time()
drain.require(pub2)
drain.on_warm([pub2])
second_through = drain.store.row(pub2)[0]
check("last 2 cents buy 24 s, joined to the first step", abs(second_through - first_through - 24) < 0.01,
      round(second_through - first_through, 3))
check("balance is exactly zero", drain.packs.store.balance(pub2) == 0)
offset[0] = second_through + 1 - time.time()
try:
    drain.require(pub2)
    check("out of time and value is a 402", False, "no PaymentRequired raised")
except PaymentRequired as exc:
    check("out of time and value is a 402", True)
    check("which offers value again", exc.packs == {"available": True, "balance": "0"}, exc.packs)
drain.close()

print("\n" + "=" * 60)
print(f"  {len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    print("  failed:", ", ".join(FAIL))
print("=" * 60)
sys.exit(1 if FAIL else 0)
