# Changelog

For details, examples and migration notes, see [CHANGELOG_FULL.md](https://github.com/ysBach/reducers/blob/main/CHANGELOG_FULL.md).

## Unreleased

- Docs use the short name `rdf` for `reducers.ndfilters` (was `ndf`).

## 0.5.0 - 2026-12-01

### Breaking

- Reducers and sigma clipping with `validate=True` raise `TypeError` for NumPy
  masked arrays. Before, they used the masked values.

### Added

- Merge `ndfiltrs` 0.2.0 into `reducers`: `reducers.ndfilters` (short name `ndf`),
  `reducers.interpolate.fixpix` and `reducers.background`. Rust: `reducers::ndfilters`.
- `import reducers` gives `reducers.ndfilters`, `reducers.interpolate` and
  `reducers.background`. Each loads on first use.
- `reducers.get_num_threads` replaces `ndfiltrs.get_num_threads`.
- Ship `py.typed`.

### Changed

- Percentiles detect a whole rank exactly. An infinite neighbour gives that infinity, not NaN.
  A gap that overflows gives a finite value. Results on finite data can change in the last bits.
- `mesh_background` RMS maps interpolate the variance and are never negative. With
  `interpolation="sextractor"`, the full RMS map no longer follows sep.
- Savitzky-Golay filters cancel an offset common to the window before rounding. The
  derivative of a constant 1e16 is now exactly 0. Other results can change in the last bits.

### Fixed

- `reject::pclip`, `reject::pclip_offset`: with `nkeep = 0` and `sigma_upper` <= 0 or NaN,
  they reject the lowest sample when it meets the rejection rule. Before, they could keep it.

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
