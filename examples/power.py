import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import altair as alt
    import marimo as mo
    import polars as pl

    import increment as incr

    return alt, incr, mo, pl


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # How many users do I need?

    Plan the size of a test before you start it. With too few users you will probably miss
    the effect you hope for. There are three questions, and each is one call:

    | You know | You ask | Call |
    |:--|:--|:--|
    | the lift you care about | how many users? | `incr.sample_size` |
    | the lift and the users | how likely am I to find it? | `incr.power` |
    | the users you can get | what is the smallest lift I can find? | `incr.mde` |

    ## Start from today's numbers

    A **baseline** says what the metric looks like without the change. Our example is
    revenue per user in 14 days: 12.40 on average, with a standard deviation of 20.70.
    The spread is larger than the average because most users spend little and a few spend
    a lot. That is common for revenue, and it is why such tests need many users.
    """)
    return


@app.cell
def _(incr):
    revenue = incr.Baseline.mean(12.40, 20.70)
    revenue
    return (revenue,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With a table of past users you need not type it:
    `incr.Baseline.from_data(users, incr.mean("revenue"))`. For a rate, such as 10% who
    buy, write `incr.Baseline.conversion(0.10)`.

    ## How many users for a lift of 3%?
    """)
    return


@app.cell
def _(incr, revenue):
    needed = incr.sample_size(revenue, lift=0.03)
    needed
    return (needed,)


@app.cell(hide_code=True)
def _(mo, needed):
    mo.md(f"""
    **{needed.n_control:,} users in each arm**, {needed.n_total:,} in all. Two settings are
    behind this number, and both are usual choices:

    - `power=0.8`: if the lift really is 3%, you will find it in 80 of 100 such tests.
    - `alpha=0.05`: if there is no lift, you will still see one in 5 of 100. That is a
      false alarm.

    ## What if I only get 20,000 per arm?
    """)
    return


@app.cell
def _(incr, revenue):
    small = incr.power(revenue, lift=0.03, n_control=20_000)
    small
    return (small,)


@app.cell
def _(incr, revenue):
    smallest = incr.mde(revenue, n_control=20_000)
    smallest
    return (smallest,)


@app.cell(hide_code=True)
def _(mo, small, smallest):
    mo.md(f"""
    You would find a real 3% lift only {small.power:.0%} of the time. What 20,000 per arm can
    find reliably is a lift of **{smallest.lift:.1%}** or more. This is called the minimum
    detectable effect. If nobody expects a lift that large, do not run the test this way.

    ## The whole picture

    The curves show the chance to find a lift for every size of test. The dashed line
    is 80%.
    """)
    return


@app.cell
def _(alt, incr, pl, revenue):
    curve = pl.DataFrame(
        [
            {"lift": f"+{lift:.0%}", "users per arm": n, "power": plan.power}
            for lift in (0.01, 0.02, 0.03, 0.05)
            for n in range(2_000, 100_001, 2_000)
            for plan in [incr.power(revenue, lift=lift, n_control=n)]
        ]
    )
    lines = (
        alt.Chart(curve)
        .mark_line()
        .encode(
            x=alt.X("users per arm:Q", axis=alt.Axis(format="~s")),
            y=alt.Y("power:Q", title="Chance to find it", axis=alt.Axis(format="%")),
            color=alt.Color("lift:N", title="True lift", sort="descending"),
            tooltip=["lift", "users per arm", alt.Tooltip("power:Q", format=".0%")],
        )
    )
    goal = alt.Chart().mark_rule(strokeDash=[4, 4], color="#666").encode(y=alt.datum(0.8))
    (lines + goal).properties(width=520, height=280)
    return


@app.cell(hide_code=True)
def _(incr, mo, revenue):
    _full, _half = (incr.sample_size(revenue, lift=lift).n_control for lift in (0.02, 0.01))
    mo.md(f"""
    Small lifts are expensive. Half the lift takes about four times the users: +2% needs
    {_full:,} per arm and +1% needs {_half:,}.

    ## Fewer users: add a covariate

    If last month's spending predicts this month's, `covariate=` takes that part of the
    noise out (see `cuped.py`). For planning, give the correlation between the two as `rho=`:
    """)
    return


@app.cell
def _(incr):
    adjusted = incr.sample_size(incr.Baseline.mean(12.40, 20.70, rho=0.5), lift=0.03)
    adjusted
    return (adjusted,)


@app.cell(hide_code=True)
def _(adjusted, mo, needed):
    mo.md(f"""
    That is {1 - adjusted.n_control / needed.n_control:.0%} fewer users for the same power.
    It holds only if the test is then analyzed with that covariate.

    ## More users: several new versions

    With four new versions there are four chances for a false alarm. `incr` shares `alpha`
    among them, so each one needs stronger evidence. Pass the plan of the test as a `Spec`
    and the size follows from it:
    """)
    return


@app.cell
def _(incr, revenue):
    five_arms = incr.Spec(
        arm="variant",
        control="control",
        design=incr.Randomized(allocation=dict.fromkeys(["control", "a", "b", "c", "d"], 0.2)),
        metrics=[incr.mean("revenue", role="primary", better="higher")],
    )
    several = incr.sample_size(revenue, five_arms, metric="revenue", lift=0.03)
    several
    return five_arms, several


@app.cell(hide_code=True)
def _(mo, needed, several):
    mo.md(f"""
    Each arm needs {several.n_control / needed.n_control - 1:.0%} more users than before,
    and there are five arms: {several.n_total:,} users instead of {needed.n_total:,}.

    ## To show that nothing got worse

    Sometimes a change need not help, it only must not hurt. Say you accept a loss of up to
    2.5%. That limit is the **margin**, and the metric is a **guardrail**. Leave
    out `lift=`, and the plan is for a change that has no effect:
    """)
    return


@app.cell
def _(five_arms, incr, revenue):
    two_arms = five_arms.replace(
        design=incr.Randomized(allocation={"control": 0.5, "treatment": 0.5})
    )
    guardrail = two_arms.replace(
        metrics=[incr.mean("revenue", role="guardrail", better="higher", margin_lift=0.025)]
    )
    harmless = incr.sample_size(revenue, guardrail, metric="revenue")
    harmless
    return harmless, two_arms


@app.cell(hide_code=True)
def _(harmless, mo):
    mo.md(f"""
    {harmless.n_control:,} per arm. Showing "no harm" is not cheaper than finding a gain.
    The narrower the margin, the more users it takes.

    ## If you want to stop early

    Looking at an ordinary test every day and stopping when it looks good gives many false
    alarms. If you want to look, plan it with `Sequential`. Then you may stop at any look:
    """)
    return


@app.cell
def _(incr, revenue, two_arms):
    looking = two_arms.replace(
        unit="user_id",
        exposed="entered",
        sequential=incr.Sequential(method="asymptotic", looks=14),
    )
    monitored = incr.sample_size(revenue, looking, metric="revenue", lift=0.03)
    monitored
    return (monitored,)


@app.cell(hide_code=True)
def _(mo, monitored, needed):
    mo.md(f"""
    There are two sizes now. In the worst case you need {monitored.n_total:,} users. If the
    lift really is 3%, you stop after about {monitored.n_expected:,} on average, against
    {needed.n_total:,} without looks. So on average this test takes
    {monitored.n_expected / needed.n_total - 1:.0%} more users, and in return you may stop as
    soon as the answer is clear.

    `monitored.sequential` is the setting to put into the plan of the test itself.
    """)
    return


if __name__ == "__main__":
    app.run()
