# Assignment in JavaScript

Choose a user's arm in Node, at the edge or in a browser. The same configuration gives the same user the same arm as in [Python](assignment.md), so one service can choose and another can check. That page is for services in Python and for a bandit's weights; this one is for JavaScript, and for running an experiment from either.

Do you already have a system that assigns users? Keep it: `incr.analyze` needs only the arm each user got.

## Install

The package is not on npm. Build it from a checkout, with Node 22 or newer, and install the file:

```bash
npm --prefix sdks/assignment-js ci
npm --prefix sdks/assignment-js run build
(cd sdks/assignment-js && npm pack)
# in your application:
npm install <checkout>/sdks/assignment-js/increment-assignment-0.0.0.tgz
```

## Choose an arm

Save the configuration as `config.json`. Shares are basis points: 10,000 is everybody.

```json
{
  "protocol": 1,
  "revision": "2025-03-01",
  "experiments": [{
    "key": "cart",
    "enrollment_bps": 3000,
    "arms": [{"key": "control", "weight_bps": 5000},
             {"key": "treatment", "weight_bps": 5000}]
  }],
  "layers": [{
    "key": "checkout",
    "ranges": [{"experiment": "cart", "start_bps": 6000, "end_bps": 10000}]
  }],
  "holdouts": [{"key": "shopping", "held_out_bps": 1000, "targets": ["checkout"]}]
}
```

Here 10% of users are held out of `checkout`. Of the rest, 40% fall to `cart`, and 30% of those enter it, half to each arm.

```js
import { readFile } from 'node:fs/promises';
import { compileAllocation } from '@increment/assignment';

const compiled = compileAllocation(JSON.parse(await readFile('config.json', 'utf8')));
for (const user of ['user-0', 'user-6', 'user-8', 'user-9']) {
  const found = await compiled.decide('checkout', user);
  console.log(user, found.status, found.arm);
}
```
```text
user-0 unallocated null
user-6 assigned treatment
user-8 not_enrolled null
user-9 held_out null
```

Ask for the layer, `checkout`, not for `cart`. An experiment in no layer is asked for by its own key. Compile once and keep the result. Give the user's id as text, and the same text everywhere: `"007"` is not `"7"`.

| `status` | What to serve |
|---|---|
| `assigned` | The arm in `arm`. For `control` that is the usual product. |
| `not_enrolled` | The usual product. The user fell to an experiment but did not enter it. |
| `unallocated` | The usual product. No experiment has the user's place in the layer. |
| `held_out` | The usual product, in everything the holdout covers. This is not the control arm. |

A faulty configuration throws at once, with `allocation.invalid_config` in the error's `code`. An unknown target or an unusable id rejects the promise, with `allocation.invalid_target` or `allocation.invalid_unit`.

## On the server or in the browser

Choose on the server if a request reaches it anyway, and send the whole decision to the page. A page that chooses by itself needs HTTPS or localhost. Never let a choice made in the browser grant access to anything.

## What to save

- **The decision,** with the user's id and the time. Nothing is saved or sent for you.
- **What the user saw,** as an event of its own, where it is shown. A user can be assigned and never see the arm.
- **Every configuration,** by its `revision`. With it, the target and the id, anyone can repeat a decision.

When you check the arm sizes, expect the weights of the arms among users who entered, not their share of all traffic.

## Measure a holdout

A holdout shows what all the experiments it covers do together. Save each user's group once, at the same point for both groups, before the user meets any covered feature:

```js
const member = await compiled.holdoutMembership('shopping', 'user-9');
console.log(member.group);
```
```text
held_out
```

In Python this is `compiled.holdout("shopping", "user-9").group`. Then compare everyone `held_out` with everyone `eligible`, also those who entered no experiment, over the same days. A new share, a new list of targets or a new population starts a new comparison.

## Change a running experiment

| Change | Who moves |
|---|---|
| A higher `enrollment_bps` | Nobody who was in; new users enter. |
| An experiment in a free part of a layer | Nobody in the other experiments. |
| Other arm weights, another range or another key | Users can change arm, enter or leave. End the experiment first, or go on serving the arm you saved. |

**A bandit** changes the weights again and again. Compute them in Python with [`incr.assignment.bandit_weights`](assignment.md) and write its `arms` into the experiment in `config.json`. Choose once for each user, save the decision, and serve the saved arm from then on.

## Run the examples

[`examples/assignment`](https://github.com/kylejcaron/increment/tree/main/examples/assignment) has a server in each language, and they print the same decisions. Copy the folder into the application that has the package. `node server.mjs` prints the decisions; with `--serve` it prints the addresses of two pages instead: one shows a decision of the server, the other makes its own.

The exact bytes that are hashed, every field and a set of test vectors are in the [protocol](../reference/assignment-protocol-v1.md).
