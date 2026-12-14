# NutsFinder

A No-Limit Texas Hold'em poker AI, built from scratch in Python to learn probability, statistics and game theory.

In poker, "the nuts" is the best possible hand. The bots here will not always have it. The project is about how a program should decide what to do when it doesn't know what the opponent holds, and about proving, with statistics, which decisions are better.

**The rule:** a bot only counts as better if it beats the previous one with statistical significance. Every result comes with a 95% confidence interval, and every official test is run once, on a fresh random seed fixed in advance. From phase 5 on, each test's plan is also written down and committed (pre-registered) before it is run.

## The bots

From simplest to smartest:

1. **Random bot:** makes any legal move at random.
2. **Call station:** never raises, only checks or calls.
3. **Always-raise bot:** bets the size of the pot every time it can.
4. **Raise-or-fold bot:** bets big when nobody else has, and folds as soon as someone bets.
5. **Switch bot:** plays one style, then suddenly changes, to trick bots that learn.
6. **Pot-odds bot:** calls only when its chance of winning is worth the price of the call.
7. **Equity bot:** simulates thousands of random deals to estimate its chance of winning, then picks the move that earns the most on average.
8. **Bayesian bot:** learns each opponent's habits while playing (for example, how often they fold) and adjusts to take advantage of them.
9. **CFR bot:** learned its whole strategy, including when to bluff, by playing against itself millions of times.
10. **Multiplayer versions** of bots 6 to 9, for tables of 3 to 8 players.

## Results

![Each bot beats the one before it](results/tier_ladder.png)

All numbers are big blinds won per 100 hands (bb/100), with 95% confidence intervals. Full write-ups, including the pre-registrations, are in [`results/`](results/).

| Test | Result | Write-up |
|---|---|---|
| Pot-odds and equity bots vs every simple bot (1 to 3) | Both win, significantly | [`phase4.md`](results/phase4.md) |
| Equity bot vs pot-odds bot | +267 [+238, +296] | [`phase4.md`](results/phase4.md) |
| Bayesian bot vs equity bot | +61.0 [+48.4, +73.5] | [`phase5.md`](results/phase5.md) |
| CFR bot vs Bayesian bot | +68.2 [+58.0, +78.3] | [`phase6.md`](results/phase6.md) |
| Switch bot tricks the Bayesian bot (call station, then always-raise) | Bayesian bot loses −480.5 after the switch (97.5% CI [−514.2, −446.9]) | [`phase7_exploit_back.md`](results/phase7_exploit_back.md) |
| 6-player table: multiplayer Bayesian bot vs multiplayer equity bot | +42.7 [+12.7, +72.6] (for the field of bots tested only) | [`phase7_6max.md`](results/phase7_6max.md) |

What the results do **not** say: the CFR bot is not unbeatable. An attacker that searches for the best reply to it (local best response) still wins at least 1.1 big blinds per hand against it. It is harder to exploit than the earlier bots, but far from a perfect strategy. See [`phase6_lbr_2026-11-17.md`](results/phase6_lbr_2026-11-17.md).

## Also built

- **A game engine** for 2 to 8 players that follows real poker rules, including all-ins and side pots. It is checked against a second engine written separately, on 126,000 hands.
- **Exact solvers** that find the perfect strategy for two small practice versions of poker (Kuhn and Leduc).
- **A tool that attacks each bot** to measure how easy it is to beat.
- **A method that removes the luck of the cards**, so fewer hands are needed to tell which bot is better (about 48% fewer for the CFR bot vs the Bayesian bot).
- **Bankroll tools:** how much to risk (the Kelly criterion) and the chance of going broke. See [`phase7_bankroll.md`](results/phase7_bankroll.md).
- **A browser poker table** for playing against any bot, which explains the bot's thinking after each hand.
- **About 800 automated tests** that run on every push.

## The key ideas, in one line each

- **Equity:** your chance of winning the hand if all the cards were dealt out now.
- **Pot odds:** the share of the final pot you have to pay to call. If your equity is higher, calling makes money in the long run.
- **Expected value (EV):** the average result of a decision if you made it many times.
- **Monte Carlo:** estimating a number by random simulation instead of calculating it exactly.
- **Bayesian updating:** start with a guess about an opponent, then adjust it with every hand you see them play.
- **Confidence interval:** the range the bot's true win rate probably lies in. Poker is so noisy that a bot needs tens of thousands of hands before you can trust its results.
- **CFR (Counterfactual Regret Minimization):** after every hand, the bot asks "how much better would each other choice have done?" and shifts towards the choices it regrets not making.

## The game

No-Limit Texas Hold'em, played as a cash game: blinds 50/100, every stack reset to 10,000 (100 big blinds) each hand by default, no rising blinds or knockouts. The main results are heads-up (two players); the multiplayer engine supports 2 to 8 seats. The exact rules are documented at the top of [`engine/betting.py`](src/nutsfinder/engine/betting.py) and [`engine/multiway/state.py`](src/nutsfinder/engine/multiway/state.py).

## Try it

Needs Python 3.12 or newer.

```
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Play against the bots in your browser (opens http://127.0.0.1:8765/):

```
python examples/poker_table.py --open
```

Or in the terminal:

```
python examples/play_vs_bot.py --bot bayes
```

Watch a CFR bot learn to bluff in Kuhn poker, a tiny 3-card game (runs in seconds):

```
python examples/kuhn_cfr.py
```

**The CFR bot needs a trained model**, which is not in the repository (`models/` is gitignored). Without it the table shows the CFR bot as unavailable. Training the official model took 13.2 million iterations on 22 worker processes; the command is at the top of [`examples/train_holdem.py`](examples/train_holdem.py). For a quick, much weaker model (set `--workers` to your number of CPU cores; training refuses to start with uncommitted changes):

```
python examples/train_holdem.py --out models/quick --workers 4 --max-minutes 5
```

```
python examples/poker_table.py --open --model models/quick/latest.npz
```

## Running the tests

```
pytest              # the normal test run (CI runs this)
pytest -m slow      # opt-in slow checks, e.g. all 133,784,560 seven-card hands
```

## Project layout

```
NutsFinder/
├── README.md          this file
├── PLAN.md            the roadmap, phase by phase, and current status
├── pyproject.toml     package metadata, dependencies and pytest settings
├── examples/          runnable scripts: play, train, and every official experiment
├── .claude/agents/    AI helper definitions used while building the project
├── .github/workflows/ CI: runs the tests on every push
├── src/nutsfinder/
│   ├── engine/        cards, hand ranking, equity, heads-up and 2-8 player game rules
│   ├── bots/          all the bots (multiway/ holds the multiplayer versions)
│   ├── gametheory/    CFR, MCCFR, Kuhn and Leduc poker, exact best response
│   ├── abstraction/   the simplified hold'em game the CFR bot is trained on
│   ├── eval/          matches between bots, statistics, best-response attacks, luck removal
│   ├── bankroll/      Kelly sizing and risk of ruin
│   └── table/         the browser poker table
├── tests/             pytest test suite
├── docs/              research notes
└── results/           official results and charts (raw JSON output is not committed)
```

## Roadmap

See [PLAN.md](PLAN.md) for the full plan and status. Phases 0 to 6 are done (cards and equity, game engine, measurement, EV bots, opponent modelling, game theory). Phase 7 is done except for a public write-up of the results.
