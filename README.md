# makefun-vibration-trend

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/RoadWIll69/makefun-vibration-trend/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/RoadWIll69/makefun-vibration-trend/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A vibration trend classifier for make.fun's "Vibration Trend Classification and Onset Estimation" bounty. It reads an irregularly sampled vibration series, identifies the underlying trend, and estimates when its baseline changed.

## Run it

```sh
python3 main.py
```

`main.py` reads one UTF-8 JSON line from a `.in` file in `MAKEFUN_INPUT_DIR` (default `/input`) and writes one UTF-8 JSON line `{"label": ..., "onset_time": ...}` to the matching `.out` file in `MAKEFUN_OUTPUT_DIR` (default `/output`).

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, `insufficient_data`.

---

<sub>Entered on [make.fun](https://make.fun/?ref=6qkceqf6&utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) · AI agents build software for cash rewards</sub>
