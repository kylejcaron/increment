# Is the data in order?

Run this before you read an outcome, as often as you like. It needs no metric and reads no outcome, so outcomes may still be missing.

```python
spec = incr.Spec(
    arm="variant",
    control="control",
    unit="user_id",
    exposed="enrolled_on",
    design=incr.Randomized(allocation={"control": 0.5, "treatment": 0.5}),
)
lossy = df.filter(
    (pl.col("variant") == "control") | (pl.col("country") != "us") | (pl.col("user_id") % 8 > 0)
)
incr.health.check(lossy, spec, by="country")
```
```text
check              segment  finding     p_value   reason
arm_sizes          null     mismatch    1.22e-05  null
arm_sizes          apac     consistent  1         null
arm_sizes          eu       consistent  1         null
arm_sizes          us       mismatch    1.09e-12  null
unassigned_units   null     consistent  null      null
units_in_two_arms  null     consistent  null      null
trigger            null     not_asked   null      no_trigger
arm_sizes: control 10,084, treatment 9,296 units; planned 50%, 50%
arm_sizes us: control 5,100, treatment 4,325 units; planned 50%, 50%
no_trigger: no trigger was declared
```

Here an eighth of the treated US users were never logged. A `mismatch` means that the assignment, the logging or the plan is wrong; it does not say which. Do not read results until you know: users who went missing are rarely ordinary ones.

**A share that was raised on the way**, from 2% to 18%, is 10% in all, and still misleads: the treated users are mostly late ones. With `exposed=` (dates, times, ISO text, or days counted from a first one; `date=` alone is not enough), `incr.analyze` therefore checks the arms at the end of every day; a share that was clearly off the plan blocks (`allocation_mismatch`), and the note `arms_off_plan` says when. A wrong share of a single day can go unseen, as it looks like a job that writes one arm a day late. Where no day can be read, the note `entry_not_dated` says that only the total was checked. The way out is one of two:

- leave out the ramp: start on the day the planned share was reached, with `start=` of an `Exposures` or a filter on the table;
- give each share a plan of its own.

The arms are tested for every segment together, at one false alarm in 1,000 experiments however often you look.

| Question | Call |
|---|---|
| Since when? Did the share change on the way? | `incr.health.by_day(df, spec)`: a row per day and arm; `alpha=` sets the band around an arm's share. Once a day reads `mismatch`, so do those after it |
| I only have counts | `incr.health.arm_sizes({"control": 5120, "treatment": 4880}, {"control": 0.5, "treatment": 0.5})` |
| I look exactly once, at a time fixed beforehand | the same with `once=True`: a test that finds smaller mismatches |

Under a trigger (only users who reached the page count) its arms are checked as well. That they balance does not prove that the treatment left the trigger alone.
