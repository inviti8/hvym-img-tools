"""Packs -- prepaid value bought from the phone (../heavymeta/docs/PACKS.md).

Same approach as test_billing.py: no network and no chain. Horizon is a fake
payment history for the payee account, so each rule about *which* payment
counts can be broken one at a time.
"""
from __future__ import annotations

import asyncio
import base64
import re
import time
from decimal import Decimal

import httpx
import pytest
from fastapi.testclient import TestClient
from nacl.signing import SigningKey

from hvym_img_tools import billing as billing_mod
from hvym_img_tools import proxy as proxy_mod
from hvym_img_tools.billing import Billing, BillingConfig, Horizon, PaymentRequired
from hvym_img_tools.core import identity as ident_mod
from hvym_img_tools.core.identity import encode_ed25519_public_key
from hvym_img_tools.packs import PACKS_TOOL, PackConfig, from_stroops, to_stroops

USDC_ISSUER = "GA5ZSEJYB37JRC5AVCIA5MOP4RHTM335X2KGX3IHOJAPP5RE34K4KZVN"
PAYEE = "GDQNY3PBOJOKYZSRMK2S7LHHGWZIUISD4QORETLMXEWXBI7KFZZMKTL3"
PHONE = "GB3C3VPSHP2B2NLGWM7P44KZPTOCFFSNEM64ZSOYFMEEJHAUC7BXQS5I"
GOOD_KEY = "test-key"


def _b64u(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


class Install:
    """An Inkternity install: a signing key and nothing on the network."""

    def __init__(self) -> None:
        self.sk = SigningKey.generate()
        self.pubkey = encode_ed25519_public_key(bytes(self.sk.verify_key))
        self._n = 0

    def sign(self, method, path, tool=PACKS_TOOL) -> dict:
        self._n += 1
        payload = (
            '{"i":"ai-request","lid":""'
            f',"m":"{method}","n":"{self._n:032x}","p":"{path}"'
            f',"t":{int(time.time())},"tool":"{tool}"}}'
        )
        raw = payload.encode()
        return {
            ident_mod.PUBKEY_HEADER: self.pubkey,
            ident_mod.AUTH_HEADER: f"{_b64u(self.sk.sign(raw).signature)}.{_b64u(raw)}",
        }


class PayeeHistory:
    """Horizon's view of the payee account's payments, oldest first."""

    def __init__(self, *, passphrase=None) -> None:
        self.passphrase = passphrase or billing_mod.NETWORK_PASSPHRASES["testnet"]
        self.records: list[dict] = []
        self.down = False
        self.reads = 0

    def pay(self, memo, amount="5", *, to=PAYEE, sender=PHONE, asset="USDC",
            kind="payment", ok=True, memo_type="text") -> "PayeeHistory":
        n = len(self.records) + 1
        record = {
            "id": str(1000 + n), "paging_token": str(1000 + n), "type": kind,
            "to": to, "from": sender, "amount": amount,
            "transaction_hash": f"{n:064x}", "transaction_successful": ok,
            "transaction": {"memo_type": memo_type, "memo": memo, "successful": ok},
        }
        if asset == "XLM":
            record["asset_type"] = "native"
        else:
            record.update(asset_type="credit_alphanum4", asset_code=asset,
                          asset_issuer=USDC_ISSUER)
        self.records.append(record)
        return self

    def factory(self):
        history = self

        class _Client:
            def __init__(self, *a, **kw):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def get(self, url, headers=None):
                request = httpx.Request("GET", url)
                if history.down:
                    raise httpx.ConnectError("down", request=request)
                if url.endswith("/"):
                    return httpx.Response(
                        200, json={"network_passphrase": history.passphrase}, request=request
                    )
                assert f"/accounts/{PAYEE}/payments" in url and "join=transactions" in url
                history.reads += 1
                cursor = re.search(r"cursor=(\d+)", url)
                after = int(cursor.group(1)) if cursor else 0
                rows = [r for r in history.records if int(r["paging_token"]) > after]
                if "order=desc" in url:
                    rows = list(reversed(history.records))
                limit = int(re.search(r"limit=(\d+)", url).group(1))
                return httpx.Response(
                    200, json={"_embedded": {"records": rows[:limit]}}, request=request
                )

        return _Client


def _billing(history=None, *, now=None, packs=None, **cfg_kw):
    base = dict(
        require_identity=True, require_payment=True, payee=PAYEE,
        usdc_issuer=USDC_ISSUER, window_s=900.0, network="testnet",
        horizon_url="https://horizon-testnet.stellar.org", db_path=":memory:",
    )
    base.update(cfg_kw)
    cfg = BillingConfig(**base)
    history = history or PayeeHistory()
    now = now if now is not None else [1000.0]
    bill = Billing(
        cfg, horizon=Horizon(cfg, client_factory=history.factory()),
        clock=lambda: now[0],
        packs=packs or PackConfig(enabled=True, sync_min_interval_s=0.0),
    )
    return bill, history, now


@pytest.fixture
def install():
    return Install()


def _buy(bill, history, pubkey, amount="5", **pay_kw):
    """Order, pay from the phone, sync. Returns the order's ref."""
    order = asyncio.run(bill.packs.order(pubkey))
    history.pay(order["ref"], amount, **pay_kw)
    asyncio.run(bill.packs.sync())
    return order["ref"]


# ------------------------------------------------------------------- money
def test_money_is_integer_stroops_both_ways():
    assert to_stroops("5") == 50_000_000
    assert to_stroops("0.05") == 500_000
    assert from_stroops(50_000_000) == "5"
    assert from_stroops(49_500_000) == "4.95"
    assert from_stroops(0) == "0"


def test_one_step_costs_a_minute_at_the_configured_rate(install):
    bill, _, _ = _billing()
    assert bill.packs.step_price == to_stroops("0.05")


# ------------------------------------------------------------------ orders
def test_an_order_offers_each_pack_size_as_a_scannable_code(install):
    bill, _, _ = _billing()
    order = asyncio.run(bill.packs.order(install.pubkey))
    assert [a["amount"] for a in order["amounts"]] == ["1", "2", "5", "10", "25"]
    ref = order["ref"]
    assert order["amounts"][0]["pay_uri"] == f"hvym:pay?to={PAYEE}&amount=1&memo={ref}&net=testnet"
    assert order["pay_to"] == PAYEE and order["network"] == "testnet"


def test_a_ref_fits_in_a_stellar_text_memo(install):
    bill, _, _ = _billing()
    ref = asyncio.run(bill.packs.order(install.pubkey))["ref"]
    assert len(ref.encode()) <= 28


def test_an_unpaid_order_is_reused_but_a_paid_one_never_is(install):
    """Reopening the popup must not mint a row each time -- but two purchases
    sharing a memo would be linkable by anyone reading the network."""
    bill, history, _ = _billing()
    first = asyncio.run(bill.packs.order(install.pubkey))["ref"]
    assert asyncio.run(bill.packs.order(install.pubkey))["ref"] == first
    history.pay(first)
    asyncio.run(bill.packs.sync())
    assert asyncio.run(bill.packs.order(install.pubkey))["ref"] != first


def test_two_installs_get_different_refs(install):
    bill, _, _ = _billing()
    other = Install()
    a = asyncio.run(bill.packs.order(install.pubkey))["ref"]
    b = asyncio.run(bill.packs.order(other.pubkey))["ref"]
    assert a != b


def test_sizes_that_would_pass_the_cap_are_not_offered(install):
    bill, history, _ = _billing()
    _buy(bill, history, install.pubkey, "25")
    _buy(bill, history, install.pubkey, "10")           # 35 held, 15 of room
    order = asyncio.run(bill.packs.order(install.pubkey))
    assert [a["amount"] for a in order["amounts"]] == ["1", "2", "5", "10"]


def test_at_the_cap_no_order_is_issued(install):
    bill, history, _ = _billing()
    _buy(bill, history, install.pubkey, "25")
    _buy(bill, history, install.pubkey, "25")
    order = asyncio.run(bill.packs.order(install.pubkey))
    assert order["full"] is True and order["ref"] is None and order["amounts"] == []


# ---------------------------------------------------------------- money in
def test_a_payment_carrying_the_ref_becomes_value(install):
    bill, history, _ = _billing()
    _buy(bill, history, install.pubkey, "5")
    assert bill.packs.balance_view(install.pubkey)["balance"] == "5"
    assert bill.packs.balance_view(install.pubkey)["approx_seconds"] == 6000


def test_the_payer_is_not_the_install(install):
    """The whole point: the phone pays, the install is credited. x402's
    `bind_payer_identity` deliberately does not apply here."""
    bill, history, _ = _billing(bind_payer_identity=True)
    _buy(bill, history, install.pubkey, "5", sender=PHONE)
    assert bill.packs.store.balance(install.pubkey) == to_stroops("5")


def test_what_arrived_is_what_is_credited(install):
    """Dollar-denominated, so an odd amount is just an odd amount of value."""
    bill, history, _ = _billing()
    _buy(bill, history, install.pubkey, "7.3")
    assert bill.packs.balance_view(install.pubkey)["balance"] == "7.3"


def test_reading_the_same_payment_twice_credits_once(install):
    bill, history, _ = _billing()
    _buy(bill, history, install.pubkey, "5")
    bill.packs.store.set_meta("cursor", "")             # force a full re-read
    assert asyncio.run(bill.packs.sync()) == 0
    assert bill.packs.store.balance(install.pubkey) == to_stroops("5")


def test_two_payments_against_one_ref_both_count(install):
    bill, history, _ = _billing()
    ref = _buy(bill, history, install.pubkey, "5")
    history.pay(ref, "10")
    asyncio.run(bill.packs.sync())
    assert bill.packs.store.balance(install.pubkey) == to_stroops("15")


@pytest.mark.parametrize(
    "pay_kw",
    [
        {"asset": "XLM"},                                # five lumens is not five dollars
        {"asset": "FAKE"},
        {"to": PHONE},                                   # not to us
        {"ok": False},                                   # did not succeed
        {"memo_type": "id"},
        {"kind": "create_account"},
    ],
)
def test_a_payment_that_is_not_dollars_to_us_is_not_value(install, pay_kw):
    bill, history, _ = _billing()
    _buy(bill, history, install.pubkey, "5", **pay_kw)
    assert bill.packs.store.balance(install.pubkey) == 0


def test_a_memo_nobody_ordered_credits_nobody(install):
    bill, history, _ = _billing()
    asyncio.run(bill.packs.order(install.pubkey))
    history.pay("not-a-ref", "5")
    assert asyncio.run(bill.packs.sync()) == 0
    assert bill.packs.store.balance(install.pubkey) == 0


def test_a_path_payment_that_delivers_dollars_counts(install):
    """The payer may send anything; what matters is what arrived."""
    bill, history, _ = _billing()
    _buy(bill, history, install.pubkey, "5", kind="path_payment_strict_receive")
    assert bill.packs.store.balance(install.pubkey) == to_stroops("5")


def test_history_from_before_packs_existed_is_not_walked(install):
    bill, history, _ = _billing()
    for _ in range(3):
        history.pay("older-than-any-order", "0.75")
    ref = _buy(bill, history, install.pubkey, "5")
    assert ref and bill.packs.store.balance(install.pubkey) == to_stroops("5")
    assert bill.packs.store.meta("cursor") == history.records[-1]["paging_token"]


def test_a_payment_that_lands_long_after_the_order_still_credits(install):
    bill, history, now = _billing()
    ref = asyncio.run(bill.packs.order(install.pubkey))["ref"]
    now[0] += 30 * 86400
    history.pay(ref, "5")
    asyncio.run(bill.packs.sync())
    assert bill.packs.store.balance(install.pubkey) == to_stroops("5")


def test_polling_is_throttled_so_we_do_not_hammer_horizon(install):
    bill, history, now = _billing(packs=PackConfig(enabled=True, sync_min_interval_s=3.0))
    asyncio.run(bill.packs.order(install.pubkey))
    asyncio.run(bill.packs.sync())
    before = history.reads
    asyncio.run(bill.packs.sync())
    assert history.reads == before
    now[0] += 3.1
    asyncio.run(bill.packs.sync())
    assert history.reads == before + 1


def test_a_testnet_horizon_cannot_credit_a_mainnet_proxy(install):
    history = PayeeHistory(passphrase=billing_mod.NETWORK_PASSPHRASES["testnet"])
    bill, _, _ = _billing(history, network="public")
    from hvym_img_tools.packs import PacksUnavailable

    with pytest.raises(PacksUnavailable):
        asyncio.run(bill.packs.order(install.pubkey))


# --------------------------------------------------------------- money out
def test_value_buys_time_one_step_at_a_time(install):
    bill, history, _ = _billing()
    _buy(bill, history, install.pubkey, "5")
    bill.require(install.pubkey)                         # does not raise
    assert bill.packs.store.balance(install.pubkey) == to_stroops("4.95")
    assert bill.store.row(install.pubkey) == (0.0, 60.0)


def test_a_bought_step_is_not_bought_again_before_it_starts(install):
    """Settle-on-grant: the step is unstarted credit until a worker is warm, and
    a burst of requests in that gap must not spend the same minute twice."""
    bill, history, _ = _billing()
    _buy(bill, history, install.pubkey, "5")
    for _ in range(5):
        bill.require(install.pubkey)
    assert bill.packs.store.balance(install.pubkey) == to_stroops("4.95")


def test_a_cold_start_that_never_warms_costs_no_time(install):
    bill, history, now = _billing()
    _buy(bill, history, install.pubkey, "5")
    bill.require(install.pubkey)
    now[0] += 3600                                       # an hour, never warm
    bill.require(install.pubkey)
    assert bill.store.row(install.pubkey) == (0.0, 60.0)
    assert bill.packs.store.balance(install.pubkey) == to_stroops("4.95")


def test_the_next_step_is_bought_before_the_current_one_ends(install):
    """Otherwise each step ends before the renewal that pays for the next, and
    the gap between them is free."""
    bill, history, now = _billing()
    _buy(bill, history, install.pubkey, "5")
    bill.require(install.pubkey)
    bill.on_warm([install.pubkey])                       # paid_through = 1060
    now[0] = 1010.0                                      # 50 s left: plenty
    bill.require(install.pubkey)
    assert bill.packs.store.balance(install.pubkey) == to_stroops("4.95")
    now[0] = 1040.0                                      # 20 s left: buy ahead
    bill.require(install.pubkey)
    bill.on_warm([install.pubkey])
    assert bill.packs.store.balance(install.pubkey) == to_stroops("4.90")
    assert bill.store.row(install.pubkey) == (1120.0, 0.0)   # contiguous, no gap


def test_an_x402_window_is_used_up_before_any_value(install):
    bill, history, now = _billing()
    _buy(bill, history, install.pubkey, "5")
    bill.store.credit_for_tx("a" * 64, install.pubkey, 900.0, now[0])
    bill.on_warm([install.pubkey])
    now[0] += 600
    bill.require(install.pubkey)
    assert bill.packs.store.balance(install.pubkey) == to_stroops("5")


def test_with_no_value_the_402_offers_both_ways_to_pay(install):
    bill, _, _ = _billing()
    with pytest.raises(PaymentRequired) as caught:
        bill.require(install.pubkey)
    assert caught.value.challenge["pay_to"] == PAYEE
    assert caught.value.packs == {"available": True, "balance": "0"}


def test_the_last_few_cents_buy_their_share_of_a_step(install):
    bill, history, _ = _billing()
    _buy(bill, history, install.pubkey, "0.02")          # 40% of a 5-cent step
    bill.require(install.pubkey)
    assert bill.packs.store.balance(install.pubkey) == 0
    assert bill.store.row(install.pubkey) == (0.0, 24.0)


def test_five_dollars_is_a_hundred_minutes(install):
    bill, history, now = _billing()
    _buy(bill, history, install.pubkey, "5")
    steps = 0
    while True:
        try:
            bill.require(install.pubkey)
        except PaymentRequired:
            break
        bill.on_warm([install.pubkey])
        now[0] = bill.store.row(install.pubkey)[0]       # run the step out
        steps += 1
        assert steps < 1000
    assert bill.packs.store.balance(install.pubkey) == 0
    assert steps == 100


def test_observing_only_spends_nothing(install):
    """With payment not enforced nothing is refused, so nothing may be charged."""
    bill, history, _ = _billing(require_payment=False)
    _buy(bill, history, install.pubkey, "5")
    bill.require(install.pubkey)
    assert bill.packs.store.balance(install.pubkey) == to_stroops("5")


def test_packs_off_is_exactly_todays_behaviour(install):
    bill, _, _ = _billing(packs=PackConfig(enabled=False))
    with pytest.raises(PaymentRequired) as caught:
        bill.require(install.pubkey)
    assert caught.value.packs is None


def test_value_survives_a_restart(install, tmp_path):
    db = tmp_path / "billing.sqlite"
    bill, history, _ = _billing(db_path=db)
    _buy(bill, history, install.pubkey, "5")
    bill.close()
    again, _, _ = _billing(history, db_path=db)
    assert again.packs.store.balance(install.pubkey) == to_stroops("5")
    assert asyncio.run(again.packs.sync()) == 0          # cursor survived too


# --------------------------------------------------------------- retention
def test_old_usage_collapses_to_a_daily_total(install):
    bill, history, now = _billing()
    _buy(bill, history, install.pubkey, "5")
    store = bill.packs.store
    for _ in range(3):
        store.debit_step(install.pubkey, bill.packs.step_price, 60.0, now[0])
    later = now[0] + 91 * 86400
    store.debit_step(install.pubkey, bill.packs.step_price, 60.0, later)
    assert store.compact_usage(later, retention_days=90) == 3
    daily = store._db.execute("SELECT seconds, stroops FROM pack_usage_daily").fetchall()
    assert [(r["seconds"], r["stroops"]) for r in daily] == [(180.0, 3 * to_stroops("0.05"))]
    assert store._db.execute("SELECT COUNT(*) AS n FROM pack_usage").fetchone()["n"] == 1


def test_an_admin_can_clear_a_refunded_balance(install):
    bill, history, _ = _billing()
    _buy(bill, history, install.pubkey, "5")
    assert bill.packs.store.zero(install.pubkey) == to_stroops("5")
    assert bill.packs.store.balance(install.pubkey) == 0


# -------------------------------------------------------------------- http
@pytest.fixture
def wired(monkeypatch, tmp_path):
    monkeypatch.setenv("HVYM_API_KEY", GOOD_KEY)
    monkeypatch.setenv("RUNPOD_API_KEY", "runpod-secret")
    monkeypatch.setenv("RUNPOD_ENDPOINT_ID", "ep123")

    def build(*, packs=None, **cfg_kw):
        real = {}

        def factory(*_a, **_kw):
            real["billing"], real["history"], _ = _billing(
                db_path=tmp_path / "billing.sqlite", packs=packs, **cfg_kw
            )
            return real["billing"]

        monkeypatch.setattr(proxy_mod, "Billing", factory)
        client = TestClient(proxy_mod.create_app())
        return client, real["billing"], real["history"]

    return build


def test_order_pay_poll_then_the_tools_open(wired, install, monkeypatch):
    """The whole story: Inkternity asks, the phone pays, the proxy notices."""
    client, bill, history = wired()

    order = client.post("/packs/order", headers=install.sign("POST", "/packs/order"))
    assert order.status_code == 200, order.text
    ref = order.json()["ref"]

    path = "/packs/order"
    waiting = client.get(path, headers=install.sign("GET", path)).json()
    assert waiting["paid"] is False and waiting["balance"] == "0"

    history.pay(ref, "5")                                # the phone, not the install
    landed = client.get(path, headers=install.sign("GET", path)).json()
    assert landed["paid"] is True and landed["balance"] == "5"
    assert landed["purchases"][0]["amount"] == "5"
    assert "payer" not in str(landed) and PHONE not in str(landed)

    async def fake_acquire(self, lease_id, label):
        return {"state": "warming", "lease_id": "L1"}

    monkeypatch.setattr(proxy_mod.WarmPool, "acquire", fake_acquire)
    warm = client.post("/warm", json={"tool": "reangle"},
                       headers=install.sign("POST", "/warm", "reangle"))
    assert warm.status_code == 200, warm.text

    balance = client.get("/packs/balance", headers=install.sign("GET", "/packs/balance"))
    assert balance.json()["balance"] == "4.95"


def test_no_value_is_a_402_that_says_value_can_be_added(wired, install):
    client, _, _ = wired()
    resp = client.post("/warm", json={"tool": "reangle"},
                       headers=install.sign("POST", "/warm", "reangle"))
    assert resp.status_code == 402
    assert resp.json()["packs"] == {"available": True, "balance": "0"}
    assert resp.json()["x402"]["pay_to"] == PAYEE        # the x402 way still works


def test_an_install_only_ever_sees_its_own_order(wired, install):
    """The order is found from the signature, so there is no reference to guess
    and none in a URL for an access log to keep."""
    client, _, history = wired()
    other = Install()
    ref = client.post("/packs/order", headers=other.sign("POST", "/packs/order")).json()["ref"]
    history.pay(ref, "5")
    assert client.get("/packs/order",
                      headers=install.sign("GET", "/packs/order")).status_code == 404
    mine = client.get("/packs/order", headers=other.sign("GET", "/packs/order")).json()
    assert mine["paid"] is True and mine["ref"] == ref


def test_no_route_carries_the_reference_in_its_path(wired):
    client, _, _ = wired()
    paths = [r.path for r in client.app.routes if r.path.startswith("/packs")]
    assert sorted(paths) == ["/packs/balance", "/packs/order", "/packs/order"]


def test_packs_routes_need_a_signed_identity(wired):
    client, _, _ = wired(require_identity=False)
    client.headers.update({"X-API-Key": GOOD_KEY})
    assert client.post("/packs/order").status_code == 401
    assert client.get("/packs/balance").status_code == 401


def test_the_routes_do_not_exist_while_packs_are_off(wired, install):
    client, _, _ = wired(packs=PackConfig(enabled=False))
    assert client.post("/packs/order",
                       headers=install.sign("POST", "/packs/order")).status_code == 404
    assert client.get("/healthz").json()["packs"] is False


def test_horizon_being_down_is_a_503_not_a_lost_order(wired, install):
    client, _, history = wired()
    history.down = True
    resp = client.post("/packs/order", headers=install.sign("POST", "/packs/order"))
    assert resp.status_code == 503


def test_packs_on_with_no_payee_refuses_to_start(wired):
    with pytest.raises(RuntimeError, match="HVYM_PACKS_ENABLED"):
        wired(payee="", require_payment=False)


def test_packs_cannot_be_sold_in_lumens(wired):
    with pytest.raises(RuntimeError, match="dollar asset"):
        wired(asset="XLM", require_payment=False)


# ------------------------------------------------- found in review, 2026-12-23
def test_a_typo_in_the_pack_sizes_is_reported_not_guessed(monkeypatch):
    monkeypatch.setenv("HVYM_PACK_AMOUNTS", "5,ten,25")
    cfg = PackConfig.from_env()
    assert cfg.amounts == (Decimal("1"), Decimal("2"), Decimal("5"), Decimal("10"), Decimal("25")), "still a usable tuple"
    assert "HVYM_PACK_AMOUNTS" in cfg.config_error
    bill, _, _ = _billing(packs=cfg)
    assert "HVYM_PACK_AMOUNTS" in cfg.misconfiguration(bill.config)


@pytest.mark.parametrize("key", [
    "HVYM_PACK_STEP_S", "HVYM_PACK_LOOKAHEAD_S", "HVYM_PACK_MAX_BALANCE",
    "HVYM_PACK_USAGE_RETENTION_DAYS", "HVYM_PACK_ORDER_RETENTION_DAYS",
])
def test_a_typo_in_a_packs_setting_cannot_stop_a_proxy_with_packs_off(monkeypatch, key):
    monkeypatch.setenv(key, "abc")
    cfg = PackConfig.from_env()                          # used to raise ValueError
    assert cfg.enabled is False and key in cfg.config_error
    monkeypatch.setenv("HVYM_API_KEY", GOOD_KEY)
    monkeypatch.setenv("RUNPOD_API_KEY", "runpod-secret")
    monkeypatch.setenv("RUNPOD_ENDPOINT_ID", "ep123")
    assert TestClient(proxy_mod.create_app()).get("/healthz").json()["packs"] is False


def test_with_packs_on_a_typo_refuses_to_start(wired, monkeypatch):
    monkeypatch.setenv("HVYM_PACK_STEP_S", "abc")
    monkeypatch.setenv("HVYM_PACKS_ENABLED", "1")
    with pytest.raises(RuntimeError, match="HVYM_PACK_STEP_S"):
        wired(packs=PackConfig.from_env())


def test_orders_nobody_paid_are_forgotten_and_paid_ones_never_are(install):
    bill, history, now = _billing()
    other = Install()
    stale = asyncio.run(bill.packs.order(install.pubkey))["ref"]
    paid = _buy(bill, history, other.pubkey, "5")

    now[0] += 31 * 86400
    asyncio.run(bill.packs.order(Install().pubkey))      # any order prunes
    assert bill.packs.store.order_owner(stale) is None
    assert bill.packs.store.order_owner(paid) == other.pubkey

    history.pay(stale, "5")                              # too late: nobody to credit
    assert asyncio.run(bill.packs.sync(force=True)) == 0
    assert bill.packs.store.balance(install.pubkey) == 0


def test_an_order_inside_the_retention_window_is_kept(install):
    bill, history, now = _billing()
    ref = asyncio.run(bill.packs.order(install.pubkey))["ref"]
    now[0] += 29 * 86400
    asyncio.run(bill.packs.order(Install().pubkey))
    history.pay(ref, "5")
    asyncio.run(bill.packs.sync(force=True))
    assert bill.packs.store.balance(install.pubkey) == to_stroops("5")


def test_a_wrong_asset_payment_for_a_real_order_is_noted_for_a_refund(install, caplog):
    bill, history, _ = _billing()
    with caplog.at_level("WARNING"):
        ref = _buy(bill, history, install.pubkey, "5", asset="XLM")
        asyncio.run(bill.packs.sync(force=True))         # read again: noted once
    rows = bill.packs.store._db.execute("SELECT * FROM pack_uncredited").fetchall()
    assert len(rows) == 1
    row = dict(rows[0])
    assert (row["ref"], row["pubkey"], row["payer"]) == (ref, install.pubkey, PHONE)
    assert (row["asset"], row["amount"], row["reason"]) == ("native", "5", "wrong asset")
    assert bill.packs.store.balance(install.pubkey) == 0
    said = [r.getMessage() for r in caplog.records if "wrong asset" in r.getMessage()]
    assert len(said) == 1, "warned once, not on every poll"
    assert PHONE not in caplog.text and ref not in caplog.text and install.pubkey not in caplog.text


def test_a_remainder_smaller_than_a_second_is_still_spent(install):
    bill, history, _ = _billing()
    _buy(bill, history, install.pubkey, "0.0000005")     # 5 stroops; a step is 500,000
    bill.require(install.pubkey)
    assert bill.packs.store.balance(install.pubkey) == 0, "nothing stranded"
    assert 0 < bill.store.row(install.pubkey)[1] < 1


def test_a_missing_payee_account_is_named_as_such(install):
    bill, history, _ = _billing()

    class _Gone(history.factory()):
        async def get(self, url, headers=None):
            if "/payments" in url:
                return httpx.Response(404, json={}, request=httpx.Request("GET", url))
            return await super().get(url, headers)

    bill.horizon._client_factory = _Gone
    with pytest.raises(Exception, match="payee account was not found") as caught:
        asyncio.run(bill.packs.order(install.pubkey))
    assert "transaction" not in str(caught.value)


def test_a_late_payment_against_an_older_code_is_seen_by_the_new_poll(install):
    bill, history, now = _billing()
    old = asyncio.run(bill.packs.order(install.pubkey))["ref"]
    now[0] += 2 * 3600                                   # past the reuse window
    new = asyncio.run(bill.packs.order(install.pubkey))["ref"]
    assert new != old

    now[0] += 5
    history.pay(old, "5")                                # the phone still had the old code
    status = asyncio.run(bill.packs.order_status(install.pubkey))
    assert status["ref"] == new and status["paid"] is True and status["balance"] == "5"

    now[0] += 5
    third = asyncio.run(bill.packs.order(install.pubkey))["ref"]
    assert third not in (old, new), "an install that has paid gets a fresh reference"
    assert asyncio.run(bill.packs.order_status(install.pubkey))["paid"] is False


def test_the_smallest_pack_is_one_dollar_and_buys_twenty_minutes(install, monkeypatch):
    monkeypatch.delenv("HVYM_PACK_AMOUNTS", raising=False)
    assert PackConfig.from_env().amounts[0] == Decimal("1")
    bill, history, _ = _billing()
    _buy(bill, history, install.pubkey, "1")
    assert bill.packs.balance_view(install.pubkey)["approx_seconds"] == 20 * 60


def test_within_a_dollar_of_the_cap_nothing_is_offered(install):
    bill, history, _ = _billing()
    _buy(bill, history, install.pubkey, "25")
    _buy(bill, history, install.pubkey, "24.5")          # 49.5 held, 0.5 of room
    order = asyncio.run(bill.packs.order(install.pubkey))
    assert order["full"] is True and order["amounts"] == []


# ----------------------------------------------------------- before go-live
def test_orders_from_one_address_are_rate_limited(wired, install):
    client, _, _ = wired(packs=PackConfig(enabled=True, sync_min_interval_s=0.0,
                                         order_rate_per_hour=3))
    codes = []
    for _ in range(5):
        caller = Install()                               # a fresh identity each time
        codes.append(client.post("/packs/order", headers={
            **caller.sign("POST", "/packs/order"), "X-Real-IP": "203.0.113.7"}))
    assert [r.status_code for r in codes] == [200, 200, 200, 429, 429]
    assert int(codes[-1].headers["Retry-After"]) > 0

    elsewhere = client.post("/packs/order", headers={
        **install.sign("POST", "/packs/order"), "X-Real-IP": "203.0.113.8"})
    assert elsewhere.status_code == 200, "another address is not affected"


def test_polling_is_not_rate_limited(wired, install):
    client, _, _ = wired(packs=PackConfig(enabled=True, sync_min_interval_s=0.0,
                                         order_rate_per_hour=1))
    hdr = {"X-Real-IP": "203.0.113.9"}
    assert client.post("/packs/order", headers={**install.sign("POST", "/packs/order"), **hdr}).status_code == 200
    for _ in range(10):
        assert client.get("/packs/order",
                          headers={**install.sign("GET", "/packs/order"), **hdr}).status_code == 200


def test_an_unsigned_flood_does_not_use_up_an_address(wired, install):
    client, _, _ = wired(packs=PackConfig(enabled=True, sync_min_interval_s=0.0,
                                         order_rate_per_hour=1))
    hdr = {"X-Real-IP": "203.0.113.10"}
    for _ in range(5):
        assert client.post("/packs/order", headers=hdr).status_code == 401
    assert client.post("/packs/order", headers={**install.sign("POST", "/packs/order"), **hdr}).status_code == 200


def test_the_limiter_forgets_after_an_hour_and_stays_bounded():
    from hvym_img_tools.packs import OrderLimiter

    now = [0.0]
    limiter = OrderLimiter(2, clock=lambda: now[0])
    assert [limiter.retry_after("a") for _ in range(3)][:2] == [0.0, 0.0]
    assert limiter.retry_after("a") > 0
    now[0] = 3601.0
    assert limiter.retry_after("a") == 0.0
    limiter.MAX_KEYS = 5
    for i in range(50):
        limiter.retry_after(f"k{i}")
    assert len(limiter._seen) <= 5
    assert OrderLimiter(0).retry_after("a") == 0.0, "0 turns it off"


def test_the_refund_view_shows_what_was_paid_and_from_where(install):
    bill, history, _ = _billing()
    _buy(bill, history, install.pubkey, "5")
    _buy(bill, history, install.pubkey, "5", asset="XLM")
    bill.require(install.pubkey)                         # spends one step
    view = bill.packs.store.refund_view(install.pubkey)
    assert [(p["stroops"], p["payer"]) for p in view["purchases"]] == [(to_stroops("5"), PHONE)]
    assert [(u["asset"], u["payer"]) for u in view["uncredited"]] == [("native", PHONE)]
    assert view["spent"] == to_stroops("0.05")
    assert bill.packs.store.balance(install.pubkey) + view["spent"] == to_stroops("5")


def test_lease_log_lines_carry_a_key_prefix_not_the_key(wired, install, monkeypatch, caplog):
    client, bill, history = wired()
    _buy(bill, history, install.pubkey, "5")

    async def fake_health(self, force=False):
        self._workers_ready = 1
        self._notify_warm()
        return 1

    async def no_ping(self):
        return None

    monkeypatch.setattr(proxy_mod.WarmPool, "_get_health", fake_health)
    monkeypatch.setattr(proxy_mod.WarmPool, "_ping", no_ping)
    with caplog.at_level("INFO"):
        r = client.post("/warm", json={"tool": "reangle"},
                        headers=install.sign("POST", "/warm", "reangle"))
    assert r.status_code == 200, r.text
    assert "warm lease acquired" in caplog.text
    assert install.pubkey not in caplog.text and install.pubkey[:8] in caplog.text
