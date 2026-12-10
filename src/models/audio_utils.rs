use anyhow::Result;
use rubato::audioadapter_buffers::{direct::SequentialSliceOfVecs, owned::InterleavedOwned};
use rubato::{
    Async, FixedAsync, Resampler, SincInterpolationParameters, SincInterpolationType,
    WindowFunction,
};

#[derive(Debug, Clone, Copy)]
pub enum ResampleQuality {
    Fast,
}

/// Resample audio from one sample rate to another.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "resampling converts bounded sample-rate ratios and non-negative sample counts for audio math"
)]
pub fn resample(
    samples: &[f32],
    from_sr: u32,
    to_sr: u32,
    quality: ResampleQuality,
) -> Result<Vec<f32>> {
    if from_sr == to_sr {
        return Ok(samples.to_vec());
    }

    let params = match quality {
        ResampleQuality::Fast => SincInterpolationParameters {
            sinc_len: 64,
            f_cutoff: Some(0.95),
            interpolation: SincInterpolationType::Nearest,
            oversampling_factor: 16,
            window: WindowFunction::Hann,
        },
    };

    let mut resampler = Async::<f32>::new_sinc(
        f64::from(to_sr) / f64::from(from_sr),
        2.0,
        &params,
        samples.len(),
        1,
        FixedAsync::Input,
    )?;

    let waves_in = vec![samples.to_vec()];
    let input = SequentialSliceOfVecs::new(&waves_in, 1, samples.len())?;
    let output_frames = resampler.process_all_needed_output_len(samples.len());
    let mut output = InterleavedOwned::new(0.0_f32, 1, output_frames);
    resampler.process_all_into_buffer(&input, &mut output, samples.len(), None)?;

    Ok(output.take_data())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SINC_LEN: usize = 64;
    const MAX_RELATIVE_RATIO: f64 = 2.0;

    // Rubato's async sinc resampler sizes its output buffer with this formula.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        clippy::suboptimal_flops,
        reason = "the resampler sizes frames with f64 ratios and non-negative frame counts"
    )]
    fn expected_output_len(input_len: usize, ratio: f64) -> usize {
        let delay = (SINC_LEN as f64 * ratio / 2.0) as usize;
        let max_output = (input_len as f64 * ratio * MAX_RELATIVE_RATIO + 10.0) as usize;
        let expected = (ratio * input_len as f64).ceil() as usize;
        delay + max_output + expected
    }

    #[test]
    fn resample_equal_rates_returns_samples_unchanged() {
        let samples = vec![0.125, -0.25, 0.5, -1.0];
        let resampled = resample(&samples, 16_000, 16_000, ResampleQuality::Fast)
            .expect("equal-rate resampling should succeed");

        assert_eq!(resampled.len(), samples.len());
        for (resampled, original) in resampled.iter().zip(&samples) {
            assert!(
                resampled.to_bits() == original.to_bits(),
                "expected {original}, got {resampled}"
            );
        }
    }

    #[test]
    fn resample_upsamples_with_doubled_rate_and_length() {
        let samples = vec![0.5, -0.5, 0.25, -0.25, 0.0, 1.0];
        let resampled =
            resample(&samples, 2, 4, ResampleQuality::Fast).expect("up-sampling should succeed");

        assert_eq!(resampled.len(), expected_output_len(samples.len(), 2.0));
        assert!(
            resampled.iter().any(|&sample| sample != 0.0),
            "resampled audio should contain non-zero samples"
        );
    }

    #[test]
    fn resample_downsamples_with_halved_rate_and_length() {
        let samples = vec![0.5, -0.5, 0.25, -0.25, 0.0, 1.0];
        let resampled =
            resample(&samples, 4, 2, ResampleQuality::Fast).expect("down-sampling should succeed");

        assert_eq!(resampled.len(), expected_output_len(samples.len(), 0.5));
        assert!(
            resampled.iter().any(|&sample| sample != 0.0),
            "resampled audio should contain non-zero samples"
        );
    }
}
