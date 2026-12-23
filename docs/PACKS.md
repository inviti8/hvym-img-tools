# PACKS.md — prepaid value, the proxy half

The design, the reasons and the privacy rules are in
`../heavymeta/docs/PACKS.md`. This page is what an operator and the Inkternity
client need: the routes, the knobs, and what was decided while building.

**Status:** built behind `HVYM_PACKS_ENABLED` (default off), unit-tested
(`tests/test_packs.py`) and rehearsed against Stellar testnet
(`scripts/packs_testnet_rehearsal.py`). It is not deployed, no order has been
paid from the real HEAVYMETA app, and the Inkternity client does not call it yet.

## What it is

A second way to become entitled to warm time, beside x402. The artist pays the
co-op from the HEAVYMETA app against a short reference; the proxy finds the
payment on the payee account and credits the install that asked. Value is spent
one step (60 s) at a time as ordinary `credit_s`, so settle-on-grant and
everything after it in `billing.py` are unchanged.

## Routes

All three are signed exactly like `/warm` (same two headers), with
**`tool = "packs"`** in the signed payload. They return 404 while packs are off
and 401 without a valid signature regardless of the rollout flags.

| Route | Does |
|---|---|
| `POST /packs/order` | Mints (or hands back) this identity's order. Returns `ref`, `pay_to`, `network`, the balance, and `amounts: [{amount, pay_uri}]` — one ready-to-render `hvym:` code per pack size that still fits under the cap. `full: true` and no ref when nothing fits. |
| `GET /packs/order` | Poll while the code is shown. Reads new payments, credits them, returns `paid`, `purchases` and the balance. 404 if this identity has never ordered. |
| `GET /packs/balance` | `balance`, `max_balance`, `approx_seconds`, `amount_per_min`. Also picks up a payment that landed after the popup closed. |

A 402 from `/warm` or `/tools/*` gains a top-level
`"packs": {"available": true, "balance": "…"}` next to `"x402"`. A client that
ignores it behaves exactly as before.

The reference is never in a URL. It is the memo of a public payment, and a URL
is logged beside an IP address.

## Client flow (Inkternity)

1. On a 402 carrying `packs`, offer "Add value". `POST /packs/order`.
2. Render `amounts[i].pay_uri` as a QR. Do not rebuild the string client-side.
3. Poll `GET /packs/order` every few seconds (the proxy reads Horizon at most
   once per 3 s however often it is asked). Stop when `paid` is true.
4. Retry the request that 402'd. No `/warm/pay` call: there is no transaction
   hash for the install to present.

## Config

| Env | Default | |
|---|---|---|
| `HVYM_PACKS_ENABLED` | off | The feature. Needs `HVYM_PAYEE_ADDRESS`, `HVYM_USDC_ISSUER`, and a dollar `HVYM_SETTLE_ASSET`; the proxy refuses to start otherwise. |
| `HVYM_PACK_AMOUNTS` | `1,2,5,10,25` | Pack sizes, dollars. $1 (20 minutes) is the entry size: $5 is about 100 minutes, more than a first try needs. |
| `HVYM_PACK_MAX_BALANCE` | `50` | Most value one install may hold. |
| `HVYM_PACK_STEP_S` | `60` | Seconds bought per debit. |
| `HVYM_PACK_LOOKAHEAD_S` | `45` | Buy the next step when less than this remains. Keep it at or above the client's renewal interval. |
| `HVYM_PACK_USAGE_RETENTION_DAYS` | `90` | Per-step usage older than this folds into daily totals. |
| `HVYM_PACK_ORDER_RATE_PER_HOUR` | `20` | Most `POST /packs/order` calls from one network address in an hour; `0` is off. Over it the route returns 429 with `Retry-After`. Polling is not limited. |
| `HVYM_PACK_ORDER_RETENTION_DAYS` | `30` | An order nobody paid is forgotten after this long. A payment against a forgotten reference credits nobody and is refunded by hand. |

A packs setting that is not a number is never replaced by a guess. With packs
off it is ignored, so a typo cannot stop the proxy; with packs on the proxy
refuses to start and names the variable.

Value is only spent while `HVYM_REQUIRE_PAYMENT` is on. In observe-only mode
nothing is refused, so nothing is charged.

## Decided while building

- **One rate.** A step costs `HVYM_AI_PRICE_PER_MIN` for every tool. The paid
  window is per identity, not per tool, so a per-tool rate would let time bought
  at the cheap rate be used on the expensive tool. Per-service rates need
  per-service windows first; not built.
- **Everything that arrives is credited.** No minimum and no refusal above the
  cap: the cap limits what is *offered*. Money that arrived is the buyer's.
- **The tail.** Time is bought up to one step plus the lookahead ahead of the
  clock, so stopping mid-session leaves at most about 105 s (9 cents) of paid
  time running. An x402 window leaves up to 15 minutes.
- **The last cents** buy their share of a step, however small, so a balance
  always reaches exactly zero.
- **`paid` means "money reached this install since this order was made"**, not
  "this reference was paid". A code scanned from an earlier popup still pays
  the same install, and the poll on the newest order reports it. Any payment
  closes all of the install's open orders, so the next popup gets a fresh
  reference.
- **Unpaid orders are forgotten after 30 days.** Identities are free to create,
  so an order table that only grew could be filled by anyone for nothing.
  Paid orders are kept for good.
- **Orders are rate-limited per network address, in the proxy.** In the proxy
  rather than nginx because the vhost was rewritten by certbot on a box that
  serves other sites, and this ships with the image. The limiter is in memory
  only: addresses and times, never beside an install key, gone within the hour.
- **Crediting is keyed on the operation id**, not the transaction hash: one
  transaction can carry two payments.
- **The reader starts at the payee's newest payment** the first time an order is
  issued. Older history cannot contain a reference.

## Operating

- **Back up `HVYM_BILLING_DB`.** Purchases can be rebuilt from the network only
  with `pack_orders`; usage cannot be rebuilt at all.
- **`pack_orders` and `pack_purchases` are the sensitive tables.** They join a
  paying account to an install key. No endpoint returns a payer; no log line
  carries one. Keep it that way, and keep IP addresses out of any log that also
  records an install key.
- **A payment in the wrong asset against a real reference** is not credited
  and is written to `pack_uncredited` (payer, asset, amount) so it can be
  refunded without searching the network. That table is as sensitive as
  `pack_purchases`. Delete the row once the refund is sent.
- **No IP addresses in logs (decided 2026-12-23).** There is no use for them
  that outweighs keeping them: order abuse is rate-limited in memory, and the
  nginx error log still records failures. `setup_nginx.sh` writes
  `access_log off;` into new vhosts. **An existing vhost has to be changed by
  hand**: add `access_log off;` inside each `server { }` block of the vhost,
  then `sudo nginx -t && sudo systemctl reload nginx`. Until that is done the
  live box is still writing addresses to `/var/log/nginx/access.log`.
- **Refund, by hand, three steps.** The proxy holds no key.
  1. `docker exec hvym-img-proxy python -m hvym_img_tools.packs show <pubkey>`
     lists each purchase (amount, paying account, transaction), anything that
     arrived but was not credited, what has been spent, and the balance left.
  2. Send the money back from the payee account to the paying account.
  3. `docker exec hvym-img-proxy python -m hvym_img_tools.packs zero <pubkey>`.

  `show` prints payer accounts: do not paste its output anywhere. The artist
  gives you their install key (it is shown in Inkternity); nothing else is
  needed to find their purchases. A fuller workflow is not designed yet.

## Trying it with the real client

`scripts/packs_e2e_server.py` serves the proxy on localhost with packs on,
payment enforced and RunPod faked, on testnet. It writes the install key the
app signs with to `<config-dir>/inkternity_dev_keys.json`; that key has no
account and no funds, which is the point of packs.

- **With the HEAVYMETA app** (default): the proxy accepts Centre's testnet USDC,
  the dollar the app holds on the practice network. The phone needs some.
- **With no phone** (`--mint`): it mints a test dollar and a throwaway payer.
  `--pay "<pay_uri>"` pays a code from that account, standing in for the scan.

Checked 2026-12-23 over real HTTP in `--mint` mode: 402 with the packs hint,
order, pay, poll to `paid`, a 200 on `/warm`, 4.95 left. In the default mode
this session checked only startup and the payee's trustline. The heavymeta
session reports a real-phone run against it the same day: the HEAVYMETA app paid
5 Circle testnet USDC with the order's memo, the proxy credited it about 20 s
later, and a wiped and restored Inkternity install read the same balance.

## Before it is turned on

1. ~~A testnet rehearsal against real Horizon.~~ **Done 2026-12-23:**
   `uv run python scripts/packs_testnet_rehearsal.py`, 42 checks, all passing
   (run again after the sizes became 1 / 2 / 5 / 10 / 25).
   It pays a real order from a second account and has the proxy find it; covers
   a plain payment and both kinds of path payment (for those, `amount` and the
   asset fields describe what arrived, as the reader assumes); refuses a
   lookalike issuer, lumens, an unordered memo, and a pack payment presented to
   `/warm/pay`; and drains a balance to exactly zero. Re-run it after any change
   to the reader. Still not done: a payment from the real HEAVYMETA app, and
   anything on mainnet.
2. The Inkternity popup.
3. Counsel's answers on prepaid value (heavymeta `PACKS.md`). **Not answered.
   Waived by the founder on 2026-12-23**, who chose to go live without them.

## Turning it on

1. Deploy a proxy image that has packs (`0.6.0` or later):
   `sudo bash update_proxy.sh 0.6.0`.
2. Add `HVYM_PACKS_ENABLED=true` to `/etc/hvym-img-tools/proxy.env` and run the
   update script again so the container restarts with it. Packs use the payee,
   issuer and network x402 already uses; there is nothing else to set.
3. `curl https://<host>/healthz` shows `"packs": true`.
4. Buy the smallest pack from your own phone before telling anyone.

To turn it off, remove the line and restart. Balances stay in the database and
are spendable again when it is turned back on; nothing is spent while off.
