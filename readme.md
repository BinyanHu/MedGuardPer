# MedGuardPer – Code for Review

This repository contains the reference implementation of MedGuardPer and several baseline defense methods compared in the paper.
The code is provided for review purposes only and is not a complete, runnable package.
The primary goal of this repository is to allow reviewers to inspect the core algorithmic logic and implementation details of MedGuardPer and the compared methods.


## Repository Structure
```css
.
├── tasks/
│   ├── median.py
│   ├── krum.py
│   ├── fl_shield.py
│   └── med_guard_per.py
├── main.py
```

`tasks/` contains the core implementations of all compared methods.
Each file corresponds to one method used in the paper:
- `median.py`
Implementation of Median robust aggregation.
- `krum.py`
Implementation of Krum and Multi-Krum defenses.
- `fl_shield.py`
Implementation of FLShield.
- `med_guard_per.py`
Implementation of MedGuardPer.

These files contain the core algorithmic components discussed in the paper.

`main.py` is intended as the entry point for experiments. Currently configured to run MedGuardPer by default.
