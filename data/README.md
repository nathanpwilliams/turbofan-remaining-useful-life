# Data

The three FD001 files are committed here (~5.5 MB total), so the repository
clones and runs without a download step:

```
data/FD001/train_FD001.txt    20,631 rows, 100 engines run to failure
data/FD001/test_FD001.txt     13,096 rows, 100 engines truncated mid-life
data/FD001/RUL_FD001.txt      100 lines, true RUL at each test engine's last cycle
```

## Source

NASA C-MAPSS Turbofan Engine Degradation Simulation Data Set, from the NASA
Prognostics Center of Excellence Data Repository. The full archive contains
four subsets (FD001–FD004); this project uses FD001 only.

- <https://data.nasa.gov/dataset/simulating-degradation-data-for-prognostic-algorithm-development>
- Mirror: <https://www.kaggle.com/datasets/behrad3d/nasa-cmaps>

## Citation

> Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). Damage Propagation
> Modeling for Aircraft Engine Run-to-Failure Simulation. *Proceedings of the
> 1st International Conference on Prognostics and Health Management (PHM08)*,
> Denver, CO, 1–9.

> Saxena, A., & Goebel, K. (2008). *Turbofan Engine Degradation Simulation
> Data Set*. NASA Prognostics Data Repository, NASA Ames Research Center,
> Moffett Field, CA.

## File layout

Whitespace-separated, no header, 26 columns in this order:

| # | Column | Meaning |
|---|--------|---------|
| 1 | `ID` | engine unit number |
| 2 | `Cycle` | time, in operational cycles |
| 3–5 | `Op S1`–`Op S3` | operational settings |
| 6–26 | `S1`–`S21` | sensor measurements |

The files only number the sensors. The names come from the table in Saxena et
al. (2008) and are stored in `turbofan_rul/sensors.py`:

| Code | NASA symbol | Meaning |
|---|---|---|
| `S1` | T2 | Fan inlet temperature |
| `S2` | T24 | LPC outlet temperature |
| `S3` | T30 | HPC outlet temperature |
| `S4` | T50 | LPT outlet temperature |
| `S5` | P2 | Fan inlet pressure |
| `S6` | P15 | Bypass duct pressure |
| `S7` | P30 | HPC outlet total pressure |
| `S8` | Nf | Physical fan speed |
| `S9` | Nc | Physical core speed |
| `S10` | epr | Engine pressure ratio |
| `S11` | Ps30 | HPC outlet static pressure |
| `S12` | phi | Fuel flow / Ps30 ratio |
| `S13` | NRf | Corrected fan speed |
| `S14` | NRc | Corrected core speed |
| `S15` | BPR | Bypass ratio |
| `S16` | farB | Burner fuel-air ratio |
| `S17` | htBleed | Bleed enthalpy |
| `S18` | Nf_dmd | Demanded fan speed |
| `S19` | PCNfR_dmd | Demanded corrected fan speed |
| `S20` | W31 | HPT coolant bleed |
| `S21` | W32 | LPT coolant bleed |
| `Op S1` | alt | Altitude setting |
| `Op S2` | Mach | Mach number setting |
| `Op S3` | TRA | Throttle setting |

LPC and HPC are the low- and high-pressure compressors; HPT and LPT are the
high- and low-pressure turbines.

Separators are runs of spaces rather than single spaces, so the files need
`sep=r"\s+"` to read correctly.

## FD001 specifics

One operating condition, one fault mode (HPC degradation). In the training
set, engines fail between 128 and 362 cycles, mean 206.31.

Eight columns carry no signal in this subset and are dropped: `Op S3`, `S1`,
`S5`, `S10`, `S16`, `S18` and `S19` hold a single value throughout, and `S6`
holds one of two values on 98% of rows.
