mod background;
mod convolution;
mod filter;
mod repair;
mod robust;
mod savgol;
mod separable;
mod variable;
mod variance;

use pyo3::prelude::*;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(convolution::convolve, module)?)?;
    module.add_function(wrap_pyfunction!(variance::convolve_noise, module)?)?;
    module.add_function(wrap_pyfunction!(separable::separable_smooth, module)?)?;
    module.add_function(wrap_pyfunction!(robust::robust_filter, module)?)?;
    module.add_function(wrap_pyfunction!(savgol::savgol_filter, module)?)?;
    module.add_function(wrap_pyfunction!(repair::fixpix, module)?)?;
    module.add_function(wrap_pyfunction!(repair::fixpix_median, module)?)?;
    module.add_function(wrap_pyfunction!(repair::fixpix_mean, module)?)?;
    module.add_function(wrap_pyfunction!(filter::window_filter, module)?)?;
    module.add_function(wrap_pyfunction!(filter::get_num_threads, module)?)?;
    module.add_function(wrap_pyfunction!(variable::variable_mean, module)?)?;
    module.add_function(wrap_pyfunction!(background::mesh_background, module)?)?;
    #[cfg(feature = "test-hooks")]
    {
        module.add_class::<filter::DetachProbe>()?;
        module.add_function(wrap_pyfunction!(
            convolution::test_convolve_after_snapshot,
            module
        )?)?;
        module.add_function(wrap_pyfunction!(
            convolution::test_convolve_during_detach,
            module
        )?)?;
        module.add_function(wrap_pyfunction!(
            repair::test_fixpix_after_snapshot,
            module
        )?)?;
        module.add_function(wrap_pyfunction!(repair::test_fixpix_during_detach, module)?)?;
        module.add_function(wrap_pyfunction!(
            filter::test_median_filter_after_snapshot,
            module
        )?)?;
        module.add_function(wrap_pyfunction!(
            filter::test_median_filter_during_detach,
            module
        )?)?;
    }
    Ok(())
}
