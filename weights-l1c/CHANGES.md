# Changes from weights-l1c (entry 7)

Three constants in `src/model.rs`, nothing else. Total 3,171,693 -> 3,171,481 bytes (-212).

- `Reg::predict`: the fast regression's counts fade faster, `-2.0 / 1000.0` -> `-2.0 / 500.0`.
- `Reg::predict`: the two regressions are blended less sharply by their errors, `* 50.0` -> `* 35.0`.
- Sign model: its weights learn more slowly, `/ 100.0 * xc` -> `/ 170.0 * xc`.

Built with rustc 1.96.0 as in the README. Verified with causes/hutter/verify.mjs: verdict "improves",
state_hash 9bb6bde8140aa7d3fca3c1273ac5fdd011fa43b2cc69c1e14cb23678e64a92cc.
