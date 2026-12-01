<!--
SPDX-FileCopyrightText: FLEXIMOD Developers

SPDX-License-Identifier: AGPL-3.0-or-later
-->

# Third-Party Software

FLEXIMOD is licensed under **AGPL-3.0-or-later**. It does not redistribute any
third-party software. The libraries below are only *declared* as dependencies in
`pyproject.toml` / `requirements.txt` and are installed by the user through a
package manager (`pip`). This file lists them together with their licenses for
transparency and license-compatibility review.

Versions reflect the environment this list was generated from; the authoritative
version constraints live in `pyproject.toml`.

## Runtime dependencies

| Package | License |
| --- | --- |
| [pandas](https://github.com/pandas-dev/pandas) | BSD-3-Clause |
| [numpy](https://github.com/numpy/numpy) | BSD-3-Clause |
| [Pyomo](https://github.com/Pyomo/pyomo) | BSD-3-Clause |
| [PyYAML](https://github.com/yaml/pyyaml) | MIT |
| [matplotlib](https://github.com/matplotlib/matplotlib) | Matplotlib License (PSF-based, BSD-compatible) |
| [seaborn](https://github.com/mwaskom/seaborn) | BSD-3-Clause |
| [plotly](https://github.com/plotly/plotly.py) | MIT |
| [nbconvert](https://github.com/jupyter/nbconvert) | BSD-3-Clause |
| [highspy](https://github.com/ERGO-Code/HiGHS) | MIT |
| [zstandard](https://github.com/indygreg/python-zstandard) | BSD-3-Clause |
| [dash](https://github.com/plotly/dash) (optional `dashboard` extra) | MIT |

## Development / quality-assurance dependencies

These are not part of the application and are used only for local development,
testing and the automated quality checks. They are not redistributed.

| Package | License |
| --- | --- |
| [pytest](https://github.com/pytest-dev/pytest) | MIT |
| [pre-commit](https://github.com/pre-commit/pre-commit) | MIT |
| [ruff](https://github.com/astral-sh/ruff) | MIT |
| [reuse](https://github.com/fsfe/reuse-tool) | GPL-3.0-or-later (tool; bundled data under Apache-2.0 / CC0-1.0) |
| [codespell](https://github.com/codespell-project/codespell) | **GPL-2.0-only** |

> **Note on codespell (GPL-2.0-only):** The Fraunhofer ISI open-source checklist
> advises against GPL-2.0-licensed third-party software for AGPL-3.0 projects.
> `codespell` is used **only** as a pre-commit quality-assurance tool; it is not
> imported or redistributed by FLEXIMOD. Whether this development-only use is
> acceptable should be confirmed as part of the ZV license-compatibility review.
