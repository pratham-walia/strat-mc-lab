# Holdout comparison (2026)

Pre-registration deviation logged in `src/holdout.py` header and README.

| candidate   |   lookback |   entry_z |   exit_z |   vol_target |   total_return |   ann_return |   sharpe |     mdd |   hit_rate |   turnover |   n_trades |
|:------------|-----------:|----------:|---------:|-------------:|---------------:|-------------:|---------:|--------:|-----------:|-----------:|-----------:|
| A_naive     |         24 |       2.5 |      1   |          0.5 |        -0.2979 |      -0.3174 |  -1.398  | -0.4041 |     0.4834 |     0.0499 |        405 |
| B_mc_robust |         48 |       2   |      0.5 |          0.5 |         0.1069 |       0.1159 |   0.4875 | -0.369  |     0.4872 |     0.0425 |        345 |
