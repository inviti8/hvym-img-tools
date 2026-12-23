"""Packs -- prepaid value for co-op services, bought from the HEAVYMETA app.

Design: `../heavymeta/docs/PACKS.md`. Read that first; this is the proxy half.

**What it adds to x402.** `billing` lets an identity pay for a warm window from
its *own* Stellar account, one on-chain payment per window. That needs the
artist to hold XLM and USDC inside Inkternity. A pack turns it around: the
artist pays the co-op from their phone, in dollars, against a short reference;
we see the payment land and credit the install that asked for the reference.
The install then needs nothing on the network at all.

**How it stays small.** A pack is only another way to obtain the window
`billing` already meters. Spending value does not grant warmth directly; it buys
one *step* of time (60 s by default) as ordinary `credit_s`, and everything
downstream -- settle-on-grant, `paid_through`, the lease -- is untouched. So
"no warm, no charge" holds here for the same reason it holds there.

**Still not custody.** A purchase is a sale of our own service; what we owe
afterwards is service, not dollars (PACKS.md "Custody and compliance"). This
module never signs, never submits and holds no key: like `billing.Horizon` it
only *reads* the payee account's payment history.

**The sensitive data is `pack_orders`.** It joins a paying account to an install
key, and that key also signs the artist's published work. Nothing in here may
put those rows in a log line, an endpoint or an export (PACKS.md "Privacy").
Log lines carry a key prefix and an amount, never a payer.

Durable state, all in the billing database:

    pack_orders:      ref -> pubkey             # who asked for this reference
    pack_purchases:   op_id -> ref, amount      # one row per payment credited
    pack_balance:     pubkey -> stroops         # integer money, never a float
    pack_usage:       append-only debits        # kept `retention_days`
    pack_usage_daily: (pubkey, day) totals      # what old usage collapses to
    pack_meta:        the Horizon paging cursor
    pack_uncredited:  payments for a real order we could not credit (refund by hand)
"""
from __future__ import annotations

import asyncio
import logging
import os
import secrets
import sqlite3
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_DOWN, ROUND_UP
from urllib.parse import quote as _urlquote

from .billing import STROOP, BillingConfig, Horizon, PaymentInvalid, WindowStore

log = logging.getLogger(__name__)

#: The `tool` every packs request is signed with. Packs are not a tool, but the
#: signed envelope binds a tool name, so the routes need one both sides agree on.
PACKS_TOOL = "packs"

#: An order reference is the MEMO_TEXT of the payment. Same size as an x402
#: price_id, for the same reason: unguessable, and well inside 28 bytes.
_REF_BYTES = 8

#: How many Horizon pages one sync will walk. A page is 200 payments, so this
#: only bites after ~2000 payments arrive between two polls -- at which point
#: the next poll simply carries on from the saved cursor.
_MAX_PAGES = 10

_PAYMENT_TYPES = {"payment", "path_payment_strict_send", "path_payment_strict_receive"}

#: $1 (20 minutes) is the entry size: the first real purchase showed that $5,
#: about 100 minutes, is more than a first try needs (founder decision,
#: 2026-12-23).
_DEFAULT_AMOUNTS = (Decimal("1"), Decimal("2"), Decimal("5"), Decimal("10"), Decimal("25"))


class PacksUnavailable(Exception):
    """Horizon could not be read. The caller's money is not at risk -- a payment
    that landed is still on the network and is credited by the next sync."""


def _env_bool(key: str, default: bool) -> bool:
    raw = os.environ.get(key)
    return default if raw is None else raw.strip().lower() in {"1", "true", "yes", "on"}


def to_stroops(amount: str | Decimal) -> int:
    """Dollars to integer stroops, rounded **down**: we never credit a fraction
    of a stroop that did not arrive."""
    return int((Decimal(str(amount)) / STROOP).to_integral_value(rounding=ROUND_DOWN))


def from_stroops(stroops: int) -> str:
    """Integer stroops to a plain decimal string ("5", "4.95", "0")."""
    value = (Decimal(stroops) * STROOP).normalize()
    return format(value if value != 0 else Decimal(0), "f")


# ------------------------------------------------------------------- config
@dataclass(frozen=True, slots=True)
class PackConfig:
    """Every packs knob. Environment only, like `BillingConfig`."""

    enabled: bool = False
    #: Seconds of time one debit buys. Small on purpose: an x402 window is 15
    #: minutes to keep on-chain payments to four an hour, but a debit is a
    #: database write, so the artist who stops after six minutes pays for six.
    step_s: float = 60.0
    #: Buy the next step once less than this much paid time remains. It has to
    #: be at least the client's renewal interval (~40 s) or each step would end
    #: before the renewal that pays for the next one, leaving a free gap.
    lookahead_s: float = 45.0
    #: Most value one install may hold (PACKS.md decision 3).
    max_balance: Decimal = Decimal("50")
    #: Pack sizes offered, in dollars.
    amounts: tuple[Decimal, ...] = _DEFAULT_AMOUNTS
    #: Per-step usage rows older than this collapse into daily totals.
    retention_days: int = 90
    #: An unpaid order is handed back rather than re-minted for this long.
    order_reuse_s: float = 3600.0
    #: Floor between two Horizon reads, so a polling client cannot turn us into
    #: a Horizon load generator.
    sync_min_interval_s: float = 3.0
    #: An order nobody paid is forgotten after this long. Identities are free
    #: to make, so without it anyone could grow the table for nothing. The
    #: cost: a payment against a reference older than this credits nobody and
    #: has to be found on the network and refunded by hand.
    order_retention_days: int = 30
    #: Most `POST /packs/order` calls one network address may make in an hour;
    #: 0 turns the limit off. Reopening the popup reuses an order, so an artist
    #: needs a handful. The limit is on the address because the thing being
    #: limited is minting identities, and an identity is free.
    order_rate_per_hour: int = 20
    #: A setting that could not be read. Kept rather than raised so that a typo
    #: in a packs variable cannot stop a proxy that has packs turned off; with
    #: packs on, `misconfiguration` reports it and the proxy refuses to start.
    config_error: str | None = None

    @classmethod
    def from_env(cls) -> "PackConfig":
        errors: list[str] = []

        def read(key: str, default: str, cast):
            raw = os.environ.get(key, default)
            try:
                return cast(raw)
            except (ValueError, ArithmeticError):
                errors.append(f"{key}={raw!r} is not a number")
                return cast(default)

        raw_amounts = os.environ.get("HVYM_PACK_AMOUNTS", "1,2,5,10,25")
        try:
            amounts = tuple(
                sorted(Decimal(part.strip()) for part in raw_amounts.split(",") if part.strip())
            )
        except InvalidOperation:
            errors.append(f"HVYM_PACK_AMOUNTS={raw_amounts!r} is not a list of numbers")
            amounts = _DEFAULT_AMOUNTS
        return cls(
            enabled=_env_bool("HVYM_PACKS_ENABLED", False),
            step_s=read("HVYM_PACK_STEP_S", "60", float),
            lookahead_s=read("HVYM_PACK_LOOKAHEAD_S", "45", float),
            max_balance=read("HVYM_PACK_MAX_BALANCE", "50", Decimal),
            amounts=amounts,
            retention_days=read("HVYM_PACK_USAGE_RETENTION_DAYS", "90", int),
            order_retention_days=read("HVYM_PACK_ORDER_RETENTION_DAYS", "30", int),
            order_rate_per_hour=read("HVYM_PACK_ORDER_RATE_PER_HOUR", "20", int),
            config_error="; ".join(errors) or None,
        )

    def misconfiguration(self, billing: BillingConfig) -> str | None:
        """Why packs cannot be offered, or None. Checked at startup."""
        if self.config_error:
            # Money settings are never guessed: a pack size or a rate that fell
            # back to its default would be sold at a price nobody chose.
            return self.config_error
        if billing.native:
            # A pack is denominated in dollars. Settling in XLM would make a
            # "$5" pack worth whatever XLM did that afternoon.
            return "packs need a dollar asset; HVYM_SETTLE_ASSET is XLM"
        broken = billing.misconfiguration()
        if broken:
            return broken
        if self.step_s <= 0:
            return "HVYM_PACK_STEP_S must be positive"
        if self.max_balance <= 0:
            return "HVYM_PACK_MAX_BALANCE must be positive"
        if not self.amounts or any(a <= 0 for a in self.amounts):
            return "HVYM_PACK_AMOUNTS must be positive numbers"
        if self.order_retention_days <= 0:
            return "HVYM_PACK_ORDER_RETENTION_DAYS must be positive"
        if self.order_rate_per_hour < 0:
            return "HVYM_PACK_ORDER_RATE_PER_HOUR must be 0 (off) or more"
        return None


# -------------------------------------------------------------------- store
class PackStore:
    """The pack tables, on the **same** SQLite connection as `WindowStore`.

    Sharing the connection is the point, not a convenience: spending value
    moves money out of `pack_balance` and time into `paid.credit_s`, and those
    two writes have to commit together. A crash between them would either take
    value for no time or grant time for no value.
    """

    def __init__(self, windows: WindowStore) -> None:
        self._db = windows._db
        self._lock = windows._lock
        with self._lock, self._db:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS pack_orders ("
                " ref TEXT PRIMARY KEY, pubkey TEXT NOT NULL,"
                " created_at REAL NOT NULL, paid INTEGER NOT NULL DEFAULT 0)"
            )
            self._db.execute(
                "CREATE INDEX IF NOT EXISTS pack_orders_pubkey ON pack_orders (pubkey)"
            )
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS pack_purchases ("
                " op_id TEXT PRIMARY KEY, tx_hash TEXT NOT NULL, ref TEXT NOT NULL,"
                " pubkey TEXT NOT NULL, payer TEXT NOT NULL,"
                " stroops INTEGER NOT NULL, at REAL NOT NULL)"
            )
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS pack_balance ("
                " pubkey TEXT PRIMARY KEY, stroops INTEGER NOT NULL DEFAULT 0)"
            )
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS pack_usage ("
                " id INTEGER PRIMARY KEY AUTOINCREMENT, pubkey TEXT NOT NULL,"
                " at REAL NOT NULL, seconds REAL NOT NULL, stroops INTEGER NOT NULL)"
            )
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS pack_usage_daily ("
                " pubkey TEXT NOT NULL, day TEXT NOT NULL,"
                " seconds REAL NOT NULL, stroops INTEGER NOT NULL,"
                " PRIMARY KEY (pubkey, day))"
            )
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS pack_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            # Payments that named a real order but could not be credited (the
            # wrong asset). Kept so the operator can refund them without
            # searching the network. As sensitive as pack_purchases.
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS pack_uncredited ("
                " op_id TEXT PRIMARY KEY, tx_hash TEXT NOT NULL, ref TEXT NOT NULL,"
                " pubkey TEXT NOT NULL, payer TEXT NOT NULL, asset TEXT NOT NULL,"
                " amount TEXT NOT NULL, reason TEXT NOT NULL, at REAL NOT NULL)"
            )

    # -- meta -------------------------------------------------------------
    def meta(self, key: str) -> str | None:
        with self._lock:
            found = self._db.execute("SELECT value FROM pack_meta WHERE key=?", (key,)).fetchone()
        return None if found is None else str(found["value"])

    def set_meta(self, key: str, value: str) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO pack_meta (key, value) VALUES (?,?)"
                " ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value),
            )

    # -- orders -----------------------------------------------------------
    def issue_order(self, pubkey: str, now: float, reuse_s: float) -> str:
        """A reference for this install to be paid against.

        An order nobody has paid yet is reused, so reopening the popup does not
        mint a row each time. A *paid* one never is: two purchases for the same
        install would then share a memo on the public network, and anyone could
        tell they went to the same place (PACKS.md "Privacy", rule 5).
        """
        with self._lock, self._db:
            found = self._db.execute(
                "SELECT ref FROM pack_orders WHERE pubkey=? AND paid=0 AND created_at > ?"
                " ORDER BY created_at DESC LIMIT 1",
                (pubkey, now - reuse_s),
            ).fetchone()
            if found:
                return str(found["ref"])
            ref = secrets.token_hex(_REF_BYTES)
            self._db.execute(
                "INSERT INTO pack_orders (ref, pubkey, created_at) VALUES (?,?,?)",
                (ref, pubkey, now),
            )
        return ref

    def order_owner(self, ref: str) -> str | None:
        """Orders never expire for crediting: money that arrives late against a
        real reference still belongs to whoever that reference was issued to."""
        with self._lock:
            found = self._db.execute(
                "SELECT pubkey FROM pack_orders WHERE ref=?", (ref,)
            ).fetchone()
        return None if found is None else str(found["pubkey"])

    def latest_order(self, pubkey: str) -> tuple[str, float] | None:
        """`(ref, created_at)` of this install's newest order."""
        with self._lock:
            found = self._db.execute(
                "SELECT ref, created_at FROM pack_orders WHERE pubkey=?"
                " ORDER BY created_at DESC, rowid DESC LIMIT 1",
                (pubkey,),
            ).fetchone()
        return None if found is None else (str(found["ref"]), float(found["created_at"]))

    def purchases_since(self, pubkey: str, since: float) -> list[dict]:
        """What was credited to this install from `since` on, whichever of its
        references the payment carried. Amounts and times only -- deliberately
        not the payer.

        By install and time, not by reference: a code scanned from an earlier
        popup still pays this install, and the artist watching the newest code
        must be told their money arrived.
        """
        with self._lock:
            rows = self._db.execute(
                "SELECT stroops, at FROM pack_purchases WHERE pubkey=? AND at >= ? ORDER BY at",
                (pubkey, since),
            ).fetchall()
        return [{"amount": from_stroops(int(r["stroops"])), "at": float(r["at"])} for r in rows]

    def prune_orders(self, now: float, retention_days: int) -> int:
        """Forget orders nobody paid within the retention window. A paid order
        is never removed: it is the only link from a purchase to its install."""
        cutoff = now - retention_days * 86400.0
        with self._lock, self._db:
            removed = self._db.execute(
                "DELETE FROM pack_orders WHERE paid=0 AND created_at < ?", (cutoff,)
            ).rowcount
        return int(removed or 0)

    def record_uncredited(self, *, op_id: str, tx_hash: str, ref: str, pubkey: str,
                          payer: str, asset: str, amount: str, reason: str, now: float) -> bool:
        """Note a payment against a real order that was not credited. False if
        this operation was already noted."""
        with self._lock, self._db:
            done = self._db.execute(
                "INSERT OR IGNORE INTO pack_uncredited"
                " (op_id, tx_hash, ref, pubkey, payer, asset, amount, reason, at)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (op_id, tx_hash, ref, pubkey, payer, asset, amount, reason, now),
            ).rowcount
        return bool(done)

    # -- money in ---------------------------------------------------------
    def credit_purchase(self, *, op_id: str, tx_hash: str, ref: str, pubkey: str,
                        payer: str, stroops: int, now: float) -> bool:
        """Record one payment and add it to the balance, atomically.

        Keyed on the *operation*, not the transaction: one transaction can carry
        two payments to us and both are money that arrived. False means this
        operation was already credited, which is what makes re-reading the same
        Horizon page harmless.
        """
        with self._lock, self._db:
            try:
                self._db.execute(
                    "INSERT INTO pack_purchases (op_id, tx_hash, ref, pubkey, payer, stroops, at)"
                    " VALUES (?,?,?,?,?,?,?)",
                    (op_id, tx_hash, ref, pubkey, payer, stroops, now),
                )
            except sqlite3.IntegrityError:
                return False
            self._db.execute(
                "INSERT INTO pack_balance (pubkey, stroops) VALUES (?,?)"
                " ON CONFLICT(pubkey) DO UPDATE SET stroops = stroops + excluded.stroops",
                (pubkey, stroops),
            )
            # Every open order of this install, not only the one paid: the next
            # popup then gets a fresh reference, and its poll does not report
            # this payment as its own.
            self._db.execute("UPDATE pack_orders SET paid=1 WHERE pubkey=? OR ref=?", (pubkey, ref))
        return True

    def balance(self, pubkey: str) -> int:
        with self._lock:
            found = self._db.execute(
                "SELECT stroops FROM pack_balance WHERE pubkey=?", (pubkey,)
            ).fetchone()
        return int(found["stroops"]) if found else 0

    # -- money out --------------------------------------------------------
    def debit_step(self, pubkey: str, price: int, step_s: float, now: float) -> float:
        """Turn one step's worth of value into unstarted time. Returns the
        seconds granted, 0.0 if there was nothing to spend.

        The last step is prorated: a balance smaller than one step buys the
        share of a step it covers and is then exactly zero, however small that
        share is. Refusing it instead would strand a few cents on every install
        forever, and rounding the share to whole seconds stranded the last
        fraction of a cent the same way.
        """
        with self._lock, self._db:
            found = self._db.execute(
                "SELECT stroops FROM pack_balance WHERE pubkey=?", (pubkey,)
            ).fetchone()
            have = int(found["stroops"]) if found else 0
            if have <= 0:
                return 0.0
            take = min(have, price)
            seconds = step_s if take == price else step_s * take / price
            self._db.execute(
                "UPDATE pack_balance SET stroops = stroops - ? WHERE pubkey=?", (take, pubkey)
            )
            self._db.execute(
                "INSERT INTO paid (pubkey, paid_through, credit_s) VALUES (?,0,?)"
                " ON CONFLICT(pubkey) DO UPDATE SET credit_s = credit_s + excluded.credit_s",
                (pubkey, seconds),
            )
            self._db.execute(
                "INSERT INTO pack_usage (pubkey, at, seconds, stroops) VALUES (?,?,?,?)",
                (pubkey, now, seconds, take),
            )
        return seconds

    def refund_view(self, pubkey: str) -> dict:
        """Admin only: what this install paid, and from where. This is the one
        place a payer is read back out, and it is never served over HTTP."""
        with self._lock:
            bought = self._db.execute(
                "SELECT at, stroops, payer, tx_hash FROM pack_purchases WHERE pubkey=? ORDER BY at",
                (pubkey,),
            ).fetchall()
            missed = self._db.execute(
                "SELECT at, amount, asset, payer, tx_hash, reason FROM pack_uncredited"
                " WHERE pubkey=? ORDER BY at",
                (pubkey,),
            ).fetchall()
            spent = self._db.execute(
                "SELECT COALESCE(SUM(stroops),0) AS s FROM pack_usage WHERE pubkey=?", (pubkey,)
            ).fetchone()
            spent_old = self._db.execute(
                "SELECT COALESCE(SUM(stroops),0) AS s FROM pack_usage_daily WHERE pubkey=?", (pubkey,)
            ).fetchone()
        return {
            "purchases": [dict(r) for r in bought],
            "uncredited": [dict(r) for r in missed],
            "spent": int(spent["s"]) + int(spent_old["s"]),
        }

    def zero(self, pubkey: str) -> int:
        """Admin: clear a balance after a refund was sent by hand. Returns what
        was removed, so the operator can check it against what they refunded."""
        with self._lock, self._db:
            found = self._db.execute(
                "SELECT stroops FROM pack_balance WHERE pubkey=?", (pubkey,)
            ).fetchone()
            had = int(found["stroops"]) if found else 0
            self._db.execute("UPDATE pack_balance SET stroops=0 WHERE pubkey=?", (pubkey,))
        return had

    # -- retention --------------------------------------------------------
    def compact_usage(self, now: float, retention_days: int) -> int:
        """Collapse per-step rows older than the retention window into one row
        per install per day. Returns how many step rows were folded away.

        The detail exists to settle a refund dispute; past that it is only a
        record of when someone was working (PACKS.md "Privacy", rule 3).
        """
        cutoff = now - retention_days * 86400.0
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO pack_usage_daily (pubkey, day, seconds, stroops)"
                " SELECT pubkey, date(at, 'unixepoch'), SUM(seconds), SUM(stroops)"
                " FROM pack_usage WHERE at < ? GROUP BY pubkey, date(at, 'unixepoch')"
                " ON CONFLICT(pubkey, day) DO UPDATE SET"
                " seconds = seconds + excluded.seconds, stroops = stroops + excluded.stroops",
                (cutoff,),
            )
            removed = self._db.execute("DELETE FROM pack_usage WHERE at < ?", (cutoff,)).rowcount
        return int(removed or 0)


# ------------------------------------------------------------------ limiter
class OrderLimiter:
    """At most `per_hour` order requests from one network address in any hour.

    In memory only, and that is deliberate: the privacy rule is that an address
    never sits beside an install key in a log or a table. This holds addresses
    and times, nothing else, and forgets them within the hour or on restart.
    """

    #: Addresses remembered at once. Past it the oldest are dropped, so the
    #: limiter cannot itself be grown without bound.
    MAX_KEYS = 20_000

    def __init__(self, per_hour: int, clock=time.time) -> None:
        self.per_hour = per_hour
        self._clock = clock
        self._seen: dict[str, list[float]] = {}

    def retry_after(self, key: str) -> float:
        """0.0 and the call is counted, or the seconds until one is allowed."""
        if self.per_hour <= 0 or not key:
            return 0.0
        now = self._clock()
        recent = [t for t in self._seen.pop(key, ()) if now - t < 3600.0]
        if len(recent) >= self.per_hour:
            self._seen[key] = recent
            return max(1.0, 3600.0 - (now - recent[0]))
        recent.append(now)
        self._seen[key] = recent              # re-inserted: newest last
        while len(self._seen) > self.MAX_KEYS:
            self._seen.pop(next(iter(self._seen)))
        return 0.0


# ------------------------------------------------------------------- facade
class Packs:
    """What `Billing` and the proxy talk to."""

    def __init__(self, config: PackConfig, billing_config: BillingConfig, horizon: Horizon,
                 windows, clock=time.time) -> None:
        self.config = config
        self._billing = billing_config
        self._horizon = horizon
        #: A callable, not a store: `Billing` opens its database lazily and this
        #: must not be the thing that forces it open at construction.
        self._windows = windows
        self._clock = clock
        self._store: PackStore | None = None
        self._sync_lock = asyncio.Lock()
        self._last_sync = float("-inf")
        self._last_compact = float("-inf")
        self._last_prune = float("-inf")
        self.order_limiter = OrderLimiter(config.order_rate_per_hour, clock)

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    @property
    def store(self) -> PackStore:
        if self._store is None:
            self._store = PackStore(self._windows())
        return self._store

    def forget_store(self) -> None:
        """The database was closed underneath us (`Billing.close`)."""
        self._store = None

    # -- pricing ----------------------------------------------------------
    @property
    def step_price(self) -> int:
        """One step, in stroops, rounded **up** for the reason `BillingConfig.amount`
        is: a price rounded down is a discount given forever."""
        raw = Decimal(str(self.config.step_s)) / Decimal(60) * self._billing.price_per_min
        return int((raw / STROOP).to_integral_value(rounding=ROUND_UP))

    def _seconds_for(self, stroops: int) -> float:
        price = self.step_price
        return 0.0 if price <= 0 else self.config.step_s * stroops / price

    # -- spending ---------------------------------------------------------
    def top_up(self, pubkey: str) -> float:
        """Buy the next step for this identity if it is about to run out.

        Called on the way into every gated request. Does nothing while a step is
        already bought and unstarted, or while enough paid time remains -- so a
        burst of requests cannot spend the same minute twice, and an x402 window
        the artist paid for on-chain is always used up before any value is.
        """
        if not self.enabled or not pubkey:
            return 0.0
        now = self._clock()
        paid_through, credit_s = self._windows().row(pubkey)
        if credit_s > 0 or paid_through - now >= self.config.lookahead_s:
            return 0.0
        seconds = self.store.debit_step(pubkey, self.step_price, self.config.step_s, now)
        if seconds:
            self._maybe_compact(now)
        return seconds

    def _maybe_compact(self, now: float) -> None:
        if now - self._last_compact < 86400.0:
            return
        self._last_compact = now
        try:
            folded = self.store.compact_usage(now, self.config.retention_days)
        except sqlite3.Error:  # retention must never be why a paid request fails
            log.warning("packs: usage compaction failed", exc_info=True)
            return
        if folded:
            log.info("packs: folded %d usage rows into daily totals", folded)

    # -- views ------------------------------------------------------------
    def balance_view(self, pubkey: str) -> dict:
        stroops = self.store.balance(pubkey)
        return {
            "balance": from_stroops(stroops),
            "max_balance": format(self.config.max_balance.normalize(), "f"),
            "approx_seconds": round(self._seconds_for(stroops)),
            "amount_per_min": format(self._billing.price_per_min.normalize(), "f"),
            "step_s": self.config.step_s,
        }

    def hint(self, pubkey: str) -> dict:
        """Rides along on a 402 so the client can offer "add value" next to the
        x402 challenge without a second round trip."""
        return {"available": True, "balance": from_stroops(self.store.balance(pubkey))}

    def pay_uri(self, ref: str, amount: Decimal | None) -> str:
        """The `hvym:` paystring the HEAVYMETA app scans (`lib/core/paystring.dart`
        there). `net` is our own network name copied through: the app refuses a
        code for the other network, which is what stops a live phone paying an
        order issued by a testnet proxy."""
        parts = [f"to={_urlquote(self._billing.payee)}"]
        if amount is not None:
            parts.append(f"amount={format(amount.normalize(), 'f')}")
        parts.append(f"memo={_urlquote(ref)}")
        parts.append(f"net={_urlquote(self._billing.network)}")
        return "hvym:pay?" + "&".join(parts)

    # -- orders -----------------------------------------------------------
    async def order(self, pubkey: str) -> dict:
        """Mint (or hand back) an order and say what may be paid against it."""
        # Before the reference exists, not after: a payment can only be found
        # by a cursor that was already in place when it landed.
        await self._ensure_cursor()
        now = self._clock()
        self._maybe_prune(now)
        have = self.store.balance(pubkey)
        room = to_stroops(self.config.max_balance) - have
        offered = [a for a in self.config.amounts if to_stroops(a) <= room]
        view = self.balance_view(pubkey)
        if not offered:
            return {**view, "ref": None, "amounts": [], "full": True}
        ref = self.store.issue_order(pubkey, now, self.config.order_reuse_s)
        view.update(
            ref=ref,
            full=False,
            pay_to=self._billing.payee,
            asset=self._billing.asset,
            issuer=self._billing.usdc_issuer,
            network=self._billing.network,
            amounts=[
                {"amount": format(a.normalize(), "f"), "pay_uri": self.pay_uri(ref, a)}
                for a in offered
            ],
        )
        return view

    def _maybe_prune(self, now: float) -> None:
        """Hourly, from the route that creates orders -- so the table is
        trimmed by the same traffic that would grow it."""
        if now - self._last_prune < 3600.0:
            return
        self._last_prune = now
        try:
            removed = self.store.prune_orders(now, self.config.order_retention_days)
        except sqlite3.Error:  # housekeeping must never be why an order fails
            log.warning("packs: order pruning failed", exc_info=True)
            return
        if removed:
            log.info("packs: forgot %d unpaid orders", removed)

    async def order_status(self, pubkey: str) -> dict | None:
        """Where this identity's most recent order stands; None if it has none.

        Looked up by identity, never by a reference in the URL: the reference is
        the memo of a public payment, and a URL lands in access logs next to an
        IP address. Keeping it out of the path keeps that pairing out of the logs
        (PACKS.md "Privacy", rule 4).
        """
        latest = self.store.latest_order(pubkey)
        if latest is None:
            return None
        ref, created_at = latest
        await self.sync()
        purchases = self.store.purchases_since(pubkey, created_at)
        return {"ref": ref, "paid": bool(purchases), "purchases": purchases,
                **self.balance_view(pubkey)}

    # -- money in ---------------------------------------------------------
    async def _page(self, cursor: str, *, order: str = "asc", limit: int = 200) -> list[dict]:
        path = (
            f"/accounts/{self._billing.payee}/payments"
            f"?order={order}&limit={limit}&join=transactions"
        )
        if cursor:
            path += f"&cursor={_urlquote(cursor)}"
        try:
            await self._horizon._check_network()
            body = await self._horizon._get(path)
        except PaymentInvalid as exc:
            reason = str(exc)
            if "not found" in reason:
                # `Horizon._get` words every 404 for the transaction lookup it
                # was written for. Here a 404 can only be the account.
                reason = "the payee account was not found on this network"
            raise PacksUnavailable(reason) from exc
        except Exception as exc:  # noqa: BLE001 - transport errors of any kind
            raise PacksUnavailable(f"horizon unreachable: {type(exc).__name__}") from exc
        return ((body.get("_embedded") or {}).get("records")) or []

    async def _ensure_cursor(self) -> None:
        """Start reading from the payee's newest payment, once.

        Nothing older can be a pack purchase -- no reference existed for it to
        carry -- and walking a busy account's whole history to learn that would
        be a slow way to credit nobody.
        """
        if self.store.meta("cursor") is not None:
            return
        async with self._sync_lock:
            if self.store.meta("cursor") is not None:
                return
            newest = await self._page("", order="desc", limit=1)
            self.store.set_meta("cursor", str(newest[0].get("paging_token") or "") if newest else "")

    async def sync(self, *, force: bool = False) -> int:
        """Read the payee's payments since the cursor and credit any that carry
        one of our references. Returns how many were credited.

        This is the difference from x402: there the client pays and hands us the
        transaction hash. Here the phone pays, the install never learns the
        hash, so we have to go and find the payment ourselves.
        """
        await self._ensure_cursor()
        now = self._clock()
        if not force and now - self._last_sync < self.config.sync_min_interval_s:
            return 0
        credited = 0
        async with self._sync_lock:
            self._last_sync = now
            cursor = self.store.meta("cursor") or ""
            for _ in range(_MAX_PAGES):
                records = await self._page(cursor)
                for record in records:
                    credited += self._credit_record(record, now)
                    cursor = str(record.get("paging_token") or cursor)
                # After the page, not per record: a crash mid-page re-reads it,
                # and re-reading is safe because crediting is keyed on op id.
                self.store.set_meta("cursor", cursor)
                if len(records) < 200:
                    break
        return credited

    def _credit_record(self, record: dict, now: float) -> int:
        if record.get("type") not in _PAYMENT_TYPES:
            return 0
        if record.get("to") != self._billing.payee:
            return 0                      # our own outgoing payments, e.g. a refund
        if record.get("transaction_successful") is False:
            return 0
        tx = record.get("transaction") or {}
        if tx.get("successful") is False:
            return 0
        if tx.get("memo_type") != "text":
            return 0
        ref = str(tx.get("memo") or "")
        owner = self.store.order_owner(ref) if ref else None
        if owner is None:
            return 0                      # an x402 window payment, or anything else
        # For a path payment these fields describe what *arrived*, which is the
        # only thing that matters: the payer may have sent anything.
        if not self._horizon._asset_matches(record):
            op_id = str(record.get("id") or "")
            noted = bool(op_id) and self.store.record_uncredited(
                op_id=op_id,
                tx_hash=str(record.get("transaction_hash") or tx.get("hash") or ""),
                ref=ref, pubkey=owner, payer=str(record.get("from") or ""),
                asset=str(record.get("asset_code") or record.get("asset_type") or ""),
                amount=str(record.get("amount") or ""), reason="wrong asset", now=now,
            )
            if noted:
                # Once per payment, and with nothing that identifies anyone.
                log.warning("packs: a payment for an order arrived in the wrong asset;"
                            " not credited, noted in pack_uncredited for a refund")
            return 0
        try:
            stroops = to_stroops(str(record.get("amount") or "0"))
        except (InvalidOperation, ValueError):
            return 0
        op_id = str(record.get("id") or "")
        if stroops <= 0 or not op_id:
            return 0
        fresh = self.store.credit_purchase(
            op_id=op_id,
            tx_hash=str(record.get("transaction_hash") or tx.get("hash") or ""),
            ref=ref, pubkey=owner, payer=str(record.get("from") or ""),
            stroops=stroops, now=now,
        )
        if not fresh:
            return 0
        balance = self.store.balance(owner)
        # Prefix of the install key and the amount. Never the payer, never the ref.
        log.info("pack credited pubkey=%s amount=%s balance=%s",
                 owner[:8], from_stroops(stroops), from_stroops(balance))
        if balance > to_stroops(self.config.max_balance):
            # The cap is enforced where it can be -- on what we offer. Money that
            # arrived anyway is the buyer's value, not ours to turn away.
            log.warning("pack balance for pubkey=%s is over the cap", owner[:8])
        return 1


# ---------------------------------------------------------------------- cli
def main(argv: list[str] | None = None) -> int:  # pragma: no cover - operator tool
    """`python -m hvym_img_tools.packs balance|show|zero <pubkey>` against HVYM_BILLING_DB.

    A refund is done by hand, in this order: `show` to see what was paid, from
    which account, and what is left; send that back from the payee account;
    then `zero` to clear the balance it paid for. `show` prints payer
    accounts, so do not paste its output anywhere.
    """
    import argparse

    parser = argparse.ArgumentParser(prog="hvym_img_tools.packs", description=main.__doc__)
    parser.add_argument("action", choices=["balance", "show", "zero"])
    parser.add_argument("pubkey")
    args = parser.parse_args(argv)
    store = PackStore(WindowStore(BillingConfig.from_env().db_path))
    if args.action == "show":
        view = store.refund_view(args.pubkey)
        for row in view["purchases"]:
            when = time.strftime("%Y-%m-%d %H:%M", time.gmtime(row["at"]))
            print(f"paid       {when}  {from_stroops(row['stroops'])}  from {row['payer']}  tx {row['tx_hash']}")
        for row in view["uncredited"]:
            when = time.strftime("%Y-%m-%d %H:%M", time.gmtime(row["at"]))
            print(f"uncredited {when}  {row['amount']} {row['asset']} ({row['reason']})"
                  f"  from {row['payer']}  tx {row['tx_hash']}")
        print(f"spent   {from_stroops(view['spent'])}")
    if args.action == "zero":
        print(f"removed {from_stroops(store.zero(args.pubkey))}")
    print(f"balance {from_stroops(store.balance(args.pubkey))}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
