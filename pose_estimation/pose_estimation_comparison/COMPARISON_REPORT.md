# RootSIFT vs SuperPoint Pose Estimation Comparison

## Executive Summary

### Processing Time

- **RootSIFT**: 410.07s total, 409.90s edge processing, 0.53s per edge
- **SuperPoint**: 446.41s total, 446.24s edge processing, 0.58s per edge
- **Speedup**: RootSIFT is 1.09x faster (edge processing: 409.90s vs 446.24s)

### Success Rate

- **RootSIFT**: 452/774 (58.4%)
- **SuperPoint**: 463/774 (59.8%)
- **Difference**: +11 edges (+1.4%)

### Error Metrics

#### Rotation Error (degrees)

- **RootSIFT**: Mean 1.16°, Median 0.68°
- **SuperPoint**: Mean 1.23°, Median 0.79°
- **Difference**: +0.08° (mean), +0.11° (median)

#### Translation Error XY (meters)

- **RootSIFT**: Mean 30.38m, Median 26.01m
- **SuperPoint**: Mean 36.84m, Median 30.31m
- **Difference**: +6.46m (mean), +4.31m (median)
- **Ratio**: 1.21x

#### Translation Error Z (meters)

- **RootSIFT**: Mean 0.35m, Median 0.30m
- **SuperPoint**: Mean 1.71m, Median 1.16m
- **Difference**: +1.36m (mean), +0.85m (median)
- **Ratio**: 4.95x

#### Translation Error 3D (meters)

- **RootSIFT**: Mean 30.39m, Median 26.01m
- **SuperPoint**: Mean 36.95m, Median 30.32m
- **Difference**: +6.56m (mean), +4.31m (median)
- **Ratio**: 1.22x

## Detailed Comparison Tables

### Processing Time

| Metric | RootSIFT | SuperPoint | Ratio |
|--------|----------|------------|-------|
| Total Time (s) | 410.07 | 446.41 | 0.92x |
| Edge Processing (s) | 409.90 | 446.24 | 0.92x |
| Time per Edge (s) | 0.53 | 0.58 | 0.91x |

### Error Metrics

| Metric | RootSIFT | SuperPoint | Difference |

|--------|----------|------------|------------|

| Rotation Error Mean (°) | 1.16 | 1.23 | +0.08 |

| Rotation Error Median (°) | 0.68 | 0.79 | +0.11 |

| Translation XY (m) Mean | 30.38 | 36.84 | +6.46 |

| Translation XY (m) Median | 26.01 | 30.31 | +4.31 |

| Translation Z (m) Mean | 0.35 | 1.71 | +1.36 |

| Translation Z (m) Median | 0.30 | 1.16 | +0.85 |

| Translation 3D (m) Mean | 30.39 | 36.95 | +6.56 |

| Translation 3D (m) Median | 26.01 | 30.32 | +4.31 |


## Conclusion

### Rotation Accuracy
Both methods achieve similar rotation accuracy (RootSIFT: 1.16° mean, SuperPoint: 1.23° mean). The difference is minimal (<0.1°), indicating both feature detectors provide reliable rotation estimation.

### Translation Accuracy
**RootSIFT achieves better translation accuracy**:
- XY Error: RootSIFT 30.38m vs SuperPoint 36.84m (21% better)
- Z Error: RootSIFT 0.35m vs SuperPoint 1.71m (79% better)
- 3D Error: RootSIFT 30.39m vs SuperPoint 36.95m (18% better)

### Processing Speed
RootSIFT is slightly faster (1.09x) for edge processing (409.90s vs 446.24s), but the difference is minimal (~36 seconds for 774 edges). Both methods process edges at similar rates (0.53s vs 0.58s per edge).

### Success Rate
SuperPoint achieves slightly higher success rate (59.8% vs 58.4%, +11 edges), indicating it may be more robust to challenging image pairs.

### Overall Assessment
- **For accuracy**: RootSIFT is preferred (better translation accuracy, especially in Z)
- **For robustness**: SuperPoint is slightly better (higher success rate)
- **For speed**: Both are comparable (RootSIFT slightly faster)

**Recommendation**: RootSIFT is recommended for this application due to superior translation accuracy, especially in altitude estimation (0.35m vs 1.71m Z error).
