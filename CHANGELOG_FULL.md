# Changelog (full)

This file keeps every detail. The short summary is in [CHANGELOG.md](CHANGELOG.md).

## Unreleased

- Docs, examples, and tests use the short name `rdf` for
  `reducers.ndfilters` (`import reducers.ndfilters as rdf`). It pairs with
  `rd` for `reducers`. The module path does not change.

## 0.5.0 - 2026-12-01

- Merge the `ndfiltrs` 0.2.0 package into `reducers`. Its filters are now
  `reducers.ndfilters` (short name `ndf`), `fixpix` is
  `reducers.interpolate.fixpix`, and `mesh_background` and `MeshBackground`
  are in `reducers.background`. The Rust code is `reducers::ndfilters`.
- `reducers.get_num_threads` replaces `ndfiltrs.get_num_threads`. Both read
  the one Rayon global thread pool.
- `import reducers` gives `reducers.ndfilters`, `reducers.interpolate`, and
  `reducers.background`. Each loads on first use.
- Rewrite `reject::pclip` and `reject::pclip_offset`. Results are unchanged
  except in one case: with `nkeep = 0` and `sigma_upper` at or below 0, or
  NaN, the old code could keep the lowest sample although it met the
  rejection rule. The new code rejects it.
- Ship `py.typed`.
- Percentiles detect a whole rank exactly, and an infinite neighbour gives
  that infinity instead of NaN: `percentile([-inf, 1, 2], 25)` is `-inf`
  and `percentile([1, inf, inf], 75)` is `inf`. A gap that overflows, as in
  `percentile([-1e308, 1e308], 25)`, gives `-5e307`. Results on finite data
  can change in the last bits.
- `mesh_background` RMS maps interpolate the variance linearly between mesh
  centers, use the nearest center outside them, and take the square root, in
  both interpolation modes. The map is never negative. With
  `interpolation="sextractor"` the full RMS map no longer follows sep. The
  Rust method is `MeshBackground::interpolate_rms_into`.
- Reducers and sigma clipping with `validate=True` raise `TypeError` for
  NumPy masked arrays. Before, they used the masked values.
- Savitzky-Golay filters subtract one sample of each window before the
  weighted sum, so an offset common to the window cancels before rounding.
  The derivative of a constant 1e16 is now exactly 0 (before, up to 4.25 in
  size), and the fitted value is exactly 1e16. Results on other data can
  change in the last bits.
- Add the `test-hooks` and `benchmark` Cargo features, used by the tests and
  the Rust benchmark.

## 0.4.2 - 2026-11-20

- Adopt BSD-3-Clause for the project and retain the imcombiners attribution.

## 0.4.1 - 2026-11-12

- Add the Rust `reject` module: IRAF `imcombine`-style per-sample `ccdclip`,
  `linearclip`, `minmax`, and `pclip` with a reusable `Workspace`, moved from
  [imcombiners](https://github.com/ysBach/imcombiners) without behavior changes.
- Fix overflow in mean: repeated `1e308` values now give mean `1e308` and
  variance `0`; population variance of `[-1e154, 1e154, -1e154, 1e154]` is
  `1e308`. Previously these results were infinite. Applies to 1-D and axis
  reductions.

## 0.4.0 - 2026-09-08

- Add reusable Rust and Python sigma-clipping APIs from
  [imcombiners](https://github.com/ysBach/imcombiners), with defaults
  changed to `nkeep=0` and `revert_on_nkeep=False` (more general).
- Speed up sigma clipping through statistics/scratch reuse, reduced Python
  overhead, and better parallel scheduling; see [performance notes](docs/quarto/performance/sigma-clipping.qmd).
- Standardize CI and tag-only trusted publishing to PyPI and crates.io.

## 0.3.2 - 2026-09-05

- Fix floating-point `[nan]median` overflow and make order statistics deterministic.

## 0.3.1 - 2026-07-14

- Speed up `[nan]var` and `[nan]std` when `return_mean=True` (by returning the
  variance (or standard deviation) and mean from one fused reduction).
- Speed up `[nan]minmax` (by computing both outputs in one fused reduction).
