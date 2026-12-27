# Contributing to Neural-CPPI

Thanks for your interest in Neural-CPPI. Contributions that make the allocation policies stronger, the evaluation sharper, or the documentation clearer are all welcome.

## Getting set up

Neural-CPPI targets Python 3.10 or newer. From a fresh clone:

```sh
python -m pip install -e ".[dev]"
python -m pip install -r portfolio_ui/requirements.txt
python -m pytest tests -q
```

The test suite is the same one CI runs on every pull request, so a
green local run is a good predictor of a green CI run.

## How to contribute

1. For a small fix, open a pull request directly. For a larger change,
   or anything that changes reported numbers, please open an issue
   first so the design can be agreed before code is written.
2. Fork the repository, create a branch from `main`, and keep the
   change focused on one thing.
3. Add or update tests with your change. Bug fixes need a regression
   test that fails on the old behavior and passes with the fix.
4. Update the documentation in the same pull request when behavior
   changes, including the README and `CHANGELOG.md` where they state
   the behavior you changed.
5. Make sure `python -m pytest tests -q` passes, then open the pull
   request against `main` with a clear description of what changed and
   why.

## Research standards

Neural-CPPI results only mean something if the evaluation stays
honest. Contributions are held to the same standard as the existing
code:

- **Causality first.** Policies, features, and regime labels may only
  use returns available at the decision point. Anything that reads a
  later return to inform an earlier allocation is leakage and will not
  be merged.
- **Costs and floors stay explicit.** Transaction costs, the protection
  floor, and rebalancing rules are part of the result. Changes that move
  reported numbers state the cost assumption and floor they were
  measured under.
- **Held-out regimes stay held out.** Training, validation, and stress
  windows stay disjoint, and resampled scenarios are labeled as
  resampled rather than presented as observed history.
- **Numbers carry their context.** Reported results state the horizon,
  the scenario source, and the seed. Fixture numbers are labeled as
  fixtures rather than compared with real-data results.
- **Baselines get a fair fight.** A learned policy is compared against
  classical CPPI and simple allocation rules under identical costs,
  floors, and scenario sets.

## Data policy

Please do not include private return histories, account data, or
personal financial records in pull requests. The bring-your-own returns
support exists so people can run the same scenario generation on their
own data locally. Code, tests with small synthetic fixtures, aggregate
results, and documentation are all welcome.

## Code style

Match the style of the surrounding code: plain Python, clear names,
docstrings that state what a function guarantees, and tests that pin
behavior with known answers where possible. There is no separate
formatter config in the repository, so consistency with nearby code is
the guide.

## Conduct

Be respectful and constructive in issues and pull requests. Critique
code and evidence, not people. GitHub's community standards apply:
https://docs.github.com/en/site-policy/github-terms/github-community-guidelines

## Security issues

Please do not report vulnerabilities in public issues. See
[SECURITY.md](SECURITY.md) for the private reporting route.
