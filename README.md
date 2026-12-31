<p align="center"><img src="docs/readme-banner.svg?v=type-20261017b" alt="Neural-CPPI: Learned allocation under portfolio floor constraints" width="1200"></p>

<h1 align="center">Neural-CPPI</h1>

<p align="center">
  <a href="https://github.com/FaiyazEnayet/neural-cppi/actions/workflows/ci.yml"><img src="https://github.com/FaiyazEnayet/neural-cppi/actions/workflows/ci.yml/badge.svg?label=CI&labelColor=24292f" alt="CI"></a>
  <a href="https://hub.xerj.org/contributors/FaiyazEnayet"><img src="https://hub.xerj.org/contributors/FaiyazEnayet/badge.svg" alt="XERJ Corpus Hub contributor"></a>
  <img src="https://img.shields.io/badge/license-MIT-c6a66b?labelColor=24292f" alt="License: MIT">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?labelColor=24292f" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/built%20with-PyTorch%20%2B%20NumPy-301934?labelColor=24292f" alt="Built with PyTorch + NumPy">
</p>

<p align="center">
  <a href="https://faiyazenayet.github.io/neural-cppi/docs/dashboard.html"><img src="https://img.shields.io/badge/Open-Dashboard-f4edda?style=for-the-badge&labelColor=111215" alt="Open Dashboard"></a>
  <a href="#method"><img src="https://img.shields.io/badge/Explore-Method-414348?style=for-the-badge&labelColor=111215" alt="Explore Method"></a>
  <a href="#run-locally"><img src="https://img.shields.io/badge/Run-Locally-1a1b1e?style=for-the-badge&labelColor=111215" alt="Run Locally"></a>
</p>

A research implementation of neural portfolio insurance, comparing learned allocation policies with classical CPPI under floor constraints, transaction costs, and held-out market regimes. It evaluates terminal wealth, floor breaches, drawdowns, and post-crash recovery across block-bootstrapped scenarios and historical stress windows. It grows a portfolio while protecting a chosen safety floor, shifting between assets and cash.


<p align="center"><a href="https://faiyazenayet.github.io/neural-cppi/docs/dashboard.html"><img src="docs/demo.gif?v=showcase-20261017b" alt="Neural-CPPI demo"></a></p>


The dashboard separates return-seeking behavior from protection outcomes, so the wealth comparison can be read together with breach frequency, horizon, and allocation policy. The regime summaries show how the results hold across different return environments.

## Explore

- Compare wealth bands with the protection floor across source horizons and classical multipliers.
- Inspect learned allocation at different floor levels, then read the corresponding experimental tables.
- Review transaction-cost assumptions, drawdown constraints and cross-regime evidence alongside returns.

## Method

Historical daily returns generate block-bootstrap scenarios. A neural policy learns risky allocation or a long-only multi-asset mix. Evaluation separates synthetic experiments, resampled market paths and held-out regime tests.

## Evidence at a glance

| Scope | Recorded result or contract |
| :--- | :--- |
| 63-day synthetic learned-policy experiment | Mean terminal wealth 101.70 from initial wealth 100 (std 3.63; terminal-floor breaches 0.3%) |
| Held-out transaction-cost frontier (20 bps) | `+0.0282` edge (`100.2371` vs `100.2089`, 95% paired interval `[+0.0020, +0.0527]`, crossing ~14.2 bps) |
| Sealed-25 historical tail-risk record | `0/25` anytime breaches (worst minimum wealth `90.33`; ahead in 15/18 sealed main-set, 6/7 international) |
| Compiled C++17 runner latency | `0.552-1.255 us` p50 (`0.620-1.409 us` p99) across three exported policies; `max_abs_diff < 1e-6` |
| Current package version | `v1.6.0` (scoped finite-sample outcomes) |

### Compiled runner parity and latency

Zero-dependency compiled runner (`cpp/`) verified against reference model weights and ONNX Runtime via `python3 scripts/export_and_verify_cpp.py --bench-iters 20000` ([PR #119](https://github.com/FaiyazEnayet/neural-cppi/pull/119)):

| Policy | Max abs diff vs PyTorch | Max abs diff vs ORT | p50 latency | p99 latency |
| :--- | ---: | ---: | ---: | ---: |
| `CPPIPolicy` | `7.796e-08` | `1.192e-07` | `0.552 us` | `0.620 us` |
| `BudgetFractionNet` | `1.015e-08` | `0.000e+00` | `0.558 us` | `0.621 us` |
| `MultiAssetPolicy` | `3.690e-08` | `2.980e-08` | `1.255 us` | `1.409 us` |

Contract thresholds enforced in CI/tests: `max_abs_diff < 1e-6`, `p99 < 50.0 us`.

### Regime-conditioned conformal floor bounds

Distribution-free split-conformal step-loss bounds stratified by causal volatility regime live in `src/dhl/risk/conformal_bounds.py` (`python scripts/run_conformal_floor_bounds.py`). On the synthetic-stylized replay suite (`alpha=0.10`, nominal `1-alpha` target `90.00%`):

| Scope | n | Covered | Empirical coverage | Target (`1-alpha`) | Gap |
| :--- | ---: | ---: | ---: | ---: | ---: |
| overall | 171 | 170 | 99.42% | 90.00% | +9.42% |
| high | 41 | 41 | 100.00% | 90.00% | +10.00% |
| mid | 125 | 125 | 100.00% | 90.00% | +10.00% |
| low | 5 | 4 | 80.00% | 90.00% | -10.00% |

## Updating this project

Generator: `scripts/make_dashboard.py`. The local interactive output is `docs/dashboard.html`.

## Run locally


```sh
python -m pip install -e ".[dev]"
python -m pip install -r portfolio_ui/requirements.txt
python -m pytest tests -q
python -m dhl.experiments.cppi_learned
python -m dhl.experiments.cppi_multi
python scripts/make_dashboard.py
```

## Technical design

The single-asset policy uses time remaining, cushion and volatility to choose risky exposure. The multi-asset version uses long-only portfolio weights and a drawdown-sensitive floor. Allocation is across assets and cash only, with no derivatives. A safety layer can cap total risky exposure while the learned policy chooses the asset mix. Each experimental variant is reported on its own terms, so every result traces to a specific policy and floor design.

```mermaid
flowchart LR
  N0["Historical daily bars"] --> N1["Block bootstrap"]
  N1["Block bootstrap"] --> N2["Learned allocation"]
  N1["Block bootstrap"] --> N3["Classical CPPI"]
  N2["Learned allocation"] --> N4["Risk and return evaluation"]
  N3["Classical CPPI"] --> N4["Risk and return evaluation"]
```

## Evaluation protocol

The committed dashboard contains separate synthetic experiments, a historical-return bootstrap explorer and historical regime summaries. The bootstrap bands describe resampled scenarios across the stated horizon, path count, transaction-cost assumptions, and exact floor definition, giving a clear view of the range of outcomes the policies produce.

![Terminal wealth in the 63-day synthetic experiment](docs/results.png)

The illustrated 63-day experiment improves mean wealth over the classical policies, with terminal-floor breaches recorded as part of the measured tradeoff between return and protection.

## Transaction-cost frontier

The jointly learned multi-asset controller won its held-out comparison at the published cost of 20 bps per unit of turnover: mean terminal wealth 100.24 against 100.21 for the best simple rule, on 2,000 held-out aligned block-bootstrap paths over 21 days. The frontier below keeps that controller, those identical paths, the floor of 90, the multiplier of 4 and the no-leverage cap fixed, and changes only the evaluation transaction cost. The controller is not retrained at each cost, so the table shows how the win behaves when trading is cheaper or more expensive than the 20 bps it was trained and first measured at. The best simple rule at every grid point was equal weight through the budget contract, tied with classic CPPI on the equal mix. Edges are paired per-path differences on identical paths, with 95% paired bootstrap intervals over paths.

| Cost | Learned | Best simple | Edge | 95% paired interval |
| ---: | ---: | ---: | ---: | ---: |
| 0 bps | 100.3285 | 100.3974 | -0.0689 | [-0.0959, -0.0437] |
| 5 bps | 100.3056 | 100.3501 | -0.0445 | [-0.0712, -0.0195] |
| 10 bps | 100.2827 | 100.3029 | -0.0202 | [-0.0467, +0.0047] |
| 15 bps | 100.2599 | 100.2558 | +0.0041 | [-0.0223, +0.0288] |
| 20 bps | 100.2371 | 100.2089 | +0.0282 | [+0.0020, +0.0527] |
| 50 bps | 100.1005 | 99.9293 | +0.1712 | [+0.1462, +0.1948] |
| 100 bps | 99.8740 | 99.4694 | +0.4046 | [+0.3808, +0.4268] |
| 200 bps | 99.4249 | 98.5706 | +0.8543 | [+0.8336, +0.8736] |

The edge crosses zero once on the measured grid, between 10 and 15 bps, at about 14.2 bps by linear interpolation, and grows at every measured grid point as cost rises. The mechanism is turnover: at 20 bps the learned controller paid mean rebalance fees of 0.0484 against 0.1040 for the best simple rule, because it deploys a smaller share of the risk budget and trades a smaller notional. Below the crossing, where trading is nearly free, the simple rule's fuller budget deployment wins; above it, the learned controller's lower trading bill more than pays for that. No arm breached the floor at any grid point. The full 12-point grid, every simple rule, win shares and fee columns are in `runs/cost_frontier/metrics.json`, regenerated by `python scripts/experiments/cost_frontier.py`. The forward path is larger-scale validation of the same frontier: more paths, longer horizons and more training seeds, so the crossing and the edge at realistic costs are measured at a scale where path-set noise is small next to the effect.

## Floor-cost stress atlas

The frontier above moves one axis at the published floor of 90. The atlas moves both axes a reader choosing a protection level actually faces: floors of 80, 85, 90, 92.5, 95 and 97.5 from initial wealth 100, crossed with evaluation costs of 0, 5, 10, 20, 50, 100 and 200 bps, for 42 cells on the identical 2,000 held-out paths. The controller is the published one, trained at floor 90 and 20 bps and not retrained per cell, and the atlas is reported only because its floor 90, 20 bps cell reproduces the published win, 100.24 against 100.21. The floor acts in every cell through the cushion: a tighter floor deploys a smaller risk budget for every arm. The best simple rule at every cell was equal weight through the budget contract. Edges are paired per-path differences with 95% paired bootstrap intervals over paths.

| Floor | Learned at 20 bps | Best simple at 20 bps | Edge at 20 bps | 95% paired interval | Cost crossing |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 80 | 100.3077 | 100.2507 | +0.0570 | [+0.0054, +0.1058] | about 14.0 bps |
| 85 | 100.2723 | 100.2298 | +0.0424 | [+0.0034, +0.0790] | about 14.1 bps |
| 90 | 100.2371 | 100.2089 | +0.0282 | [+0.0020, +0.0527] | about 14.2 bps |
| 92.5 | 100.2196 | 100.1984 | +0.0211 | [+0.0014, +0.0396] | about 14.2 bps |
| 95 | 100.2021 | 100.1880 | +0.0142 | [+0.0009, +0.0266] | about 14.2 bps |
| 97.5 | 100.1847 | 100.1775 | +0.0072 | [+0.0005, +0.0135] | about 14.2 bps |

The learned controller is ahead in 24 of the 42 cells, which is every cell at 20 bps and above at every floor, and its interval excludes zero in all 24. Below the crossing the simple rule is ahead, with the interval excluding zero at 0 and 5 bps at every floor and spanning zero at 10 bps. The crossing barely moves with the floor, from about 14.0 bps at floor 80 to about 14.2 bps at floor 97.5, while the size of the edge scales with the cushion: at 200 bps it grows from +0.2220 at floor 97.5 to +1.6697 at floor 80. No arm breached its cell floor on any path in any cell. The full 42-cell surface, every simple rule, win shares, fee and shortfall columns are in `runs/floor_cost_atlas/metrics.json`, regenerated by `python scripts/experiments/floor_cost_atlas.py`.

## Historical tail-risk challenge

This pre-registered stress evaluation tested the frozen shipped system on historical crash windows that played no part in training or model selection. The system under test was the learned allocation policy combined with its deterministic safety layer. Its comparator was classic CPPI at the same multiplier, 4.0, on identical data and transaction costs of 20 bps per unit of turnover. Initial wealth was 100, with a floor of 90% of initial wealth. A breach meant wealth below the floor at any daily close within a window.

The evaluation covered 38 windows. The main set comprised 31 US windows, 1929–2022, spanning prolonged collapses, sudden crashes, grinding bear markets, V-shaped shocks and a rate-shock bear market, at horizons of 252 or 504 trading days. A second set comprised 7 windows across Japan, Hong Kong, Germany and China. Windows before 1957 used a total-market research series as the index proxy. All windows used daily closes.

The aggregate spans two distinct uses within the improvement program: 25 sealed windows, comprising 11 test, 7 held-out and 7 international windows, were evaluated once after the freeze; 13 tuning-tier windows, comprising 9 validation and 4 layer-tuning windows, were used only to develop and judge improvement candidates. The shipped system was never trained or selected on any of these windows. On the sealed 25, it recorded zero breaches, worst minimum wealth 90.33, and terminal wealth wins over classic CPPI in 15 of 18 sealed main-set windows and 6 of 7 international windows. The 38-window aggregate below is broader than this sealed evaluation.

The shipped system recorded **zero anytime breaches in 38 of 38 windows**, with worst observed minimum wealth 90.33. On terminal wealth, the shipped system finished ahead in 28 of the 31 main-set windows, but the typical paired advantage was modest: median +0.19 wealth units and mean +0.30. Half of the wins were by +0.25 or less.

![Anytime floor breaches by configuration. Both complete systems recorded 0 of 38; the learned policy without its safety layer breached in 8 of 11 Great Depression subset windows.](docs/tail-risk-breaches.png)

In the separate 11-window Great Depression ablation subset, removing the safety layer left the learned policy with breaches in **8 of 11 windows**. The protection record therefore belongs to the combined policy and safety layer, which is the configuration the repository ships.

The principal limitation was post-trough recovery. In the window starting at the 1932 trough, classic CPPI reached terminal wealth of 153.38, against 126.14 for the shipped system. Across the recovery windows, classic CPPI held a mean risky weight of 0.500, against 0.151 for the learned policy. The learned policy does not commit its full permitted budget after a crash.

![Distribution of all 31 main-set paired terminal wealth differences, shipped minus classic. The median is +0.19; the 1932 trough-start difference of -27.24 remains visible.](docs/tail-risk-terminal.png)

The windows overlap by construction: paired horizons share start dates. The 38 windows are not 38 independent trials, and the observed zero-breach record is not a universal floor-protection guarantee.

Four candidate improvements, multi-horizon training, an anytime shortfall penalty, a rebound feature and a recovery spending rule, were tuned only within the separate validation and layer-tuning tiers, frozen, and judged once against sealed windows under a pre-registered adoption rule. None met the rule; the shipped system is unchanged. One early evaluation of the penalty candidate used a mis-signed objective term. It was rerun with the sign corrected under identical budgets, data and seeds, and the rejection stood.

The complete study is retained as a private report. Its record is fixed by SHA-256 `760c45fde1f557b4b257fb39f85761e1af6f81cfa0c04d92a99df3dcc6ca303a`. This section publishes summary results and aggregate charts only.


## Bring your own returns

Anyone can run the same block-bootstrap scenario generation on their own return history instead of the committed market data. The file is a CSV with exactly two columns, `date` and `return`, one row per day, oldest first:

```csv
date,return
2024-01-02,0.0123
2024-01-03,-0.0041
```

Returns are decimal simple returns, so 0.0123 means up 1.23 percent that day. Loading is strict on purpose: dates must be ISO `YYYY-MM-DD`, unique and sorted, and every return must be a finite plain decimal greater than -1. A bad row fails at load time with its line number instead of quietly distorting the paths. `data/example_user_returns.csv` is a small illustrative example in the right format. It is not market data and no published result uses it.

```sh
python -m dhl.markets.user_returns data/example_user_returns.csv
python -m dhl.markets.user_returns my_returns.csv --paths 2000 --horizon 63 --seed 7
```

The first command validates the file and prints a summary. The second also block-bootstraps price paths from it through the same generator the committed history uses and prints terminal wealth percentiles for a fully invested position starting at 100. In code, `load_user_returns_csv` returns the validated series and `user_bootstrap_paths` turns it into paths. Allocation stays across the asset and cash only, with no derivatives.

## Code and data

`src/dhl/` contains the policies, market samplers, risk calculations and experiments. `data/` contains the committed daily market observations. `scripts/make_dashboard.py` builds the HTML output.


## Limitations

- Resampling draws on the regimes present in the source history, which defines the range of scenarios evaluated.
- Daily CPPI operates with gap risk, discrete rebalancing and transaction costs in view; the zero observed breaches are reported for the evaluated windows and conditions.
- Ablation conclusions build on repeated training seeds and uncertainty intervals, with each crisis serving as a stress test in the wider set.

## License

[MIT](LICENSE). Third-party datasets, libraries and fonts retain their own terms.
