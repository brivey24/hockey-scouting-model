# The Long Change

A scouting tool that looks at junior hockey players and estimates who will be good in Division I college hockey. I built it for the Army West Point hockey staff to help decide who to watch, who is realistic to recruit, and which games are worth the trip.

**[Try the live demo](https://brivey24.github.io/hockey-scouting-model/)**. Every player in the demo is made up. The version the coaches use has real players and is private.

![The board that ranks players by how good and how gettable they are](docs/board.png)

## What it does

- Rates every American in six junior leagues from 1 to 99.
- Ranks players by whether a school like Army could actually land them, not just by talent.
- Finds current juniors who look like a college player did at the same age.
- Plans scouting trips around the team's own schedule.
- Builds future lineups from the roster, commits and targets.
- Shows its own mistakes, including past calls it got wrong.

![Lineup builder](docs/lineup.png)

## How it works

1. **Clean and link.** Stats from 12 junior leagues and every Division I school are matched to one person each, by name and birthdate. That includes nicknames, typos and players who show up under two birthdates.
2. **Put leagues on one scale.** Players who changed leagues show how much harder one league is than another. That turns a point in the NAHL or OHL into an expected college point.
3. **Answer two questions.** Does he make Division I (logistic regression averaged with LightGBM), and how good is he once there (ridge regression averaged with LightGBM)?
4. **Test it honestly.** Each class is scored by a model trained only on earlier seasons.

## Results on real data

Tested on classes from 2018-19 to 2025-26, which the model had not seen.

| Test | Result |
|---|---|
| Shown two players, picks the one who becomes better in college | 72 times in 100 |
| Same test, only players who went to Atlantic Hockey | 60 in 100 |
| Same test, only players from the NAHL | 63 in 100 |
| Top 50 of the "gettable" board who went to Atlantic Hockey | 20 in 100, against 9 in 100 overall |

A coin flip is 50.

**What matters most:** age for the level, then even-strength scoring, then power-play scoring. Size alone gets it right 53 times in 100.

**What it can't do:** goalies are close to a guess, late bloomers don't stand out in any stat I tried, and it knows nothing about ice time, skating or character. It decides who to watch. Watching decides the rest.

**A mistake worth sharing:** an early version looked much better because players' own later results had leaked into training. Taking the leak out erased the gain, so I threw that version away.

## On the record

On December 27, 2026 I saved the real version's projections for 1,361 players, before any of them had college results. The file stays private, but this is its SHA-256 fingerprint:

```
67d4538a99575283273e7af534120e29f832183c9fe302692a74f69c7a271f8c
```

The private site checks them against what really happens. If a single number in the file changes, the fingerprint won't match.

## Run it yourself

You need Python 3.11 or newer.

```
pip install -r requirements.txt
python demo/make_demo_data.py
python scripts/01_build_dataset.py
python scripts/08_chemistry.py
python scripts/03_score.py
python scripts/07_bias_check.py
python scripts/04_export.py
python scripts/05_standalone.py
```

That takes about two minutes. Then open `hockey-scouting.html`.

`demo/make_demo_data.py` invents a hockey world: each player gets a hidden talent number, and his stats come from that plus luck. The model never sees the talent, so it has to find it.

## What is in here

| Path | What it is |
|---|---|
| `scripts/01_build_dataset.py` | Raw text to clean, linked tables |
| `scripts/features.py`, `scripts/model.py` | League translation, features and the models |
| `scripts/03_score.py` | Season-by-season testing and scoring |
| `scripts/04_export.py` | Everything the page needs, in one file |
| `scripts/07_bias_check.py` | Checks the model isn't tilted toward Army |
| `scripts/08_chemistry.py` | Who has played together |
| `scripts/09_lock.py` | Encrypts the private version (AES-256-GCM) so it opens only with a password |
| `site/index.html` | The whole website, in plain JavaScript with no framework |
| `demo/` | The made-up data |

## What is not in here

Real player data, projections, staff notes and the scripts that collect stats. Sources for the real version are public league stat pages, College Hockey News and Matthew Auchincloss's commitment tracker.

I built this with Claude (Anthropic) as a coding partner.

Independent project. Not affiliated with or endorsed by any league, school or the U.S. Army.
