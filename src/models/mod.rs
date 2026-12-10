#[cfg(feature = "candle")]
pub mod audio_utils;
pub mod download;
pub mod stt_model;
#[cfg(feature = "candle")]
pub mod voxtral;
#[cfg(feature = "candle")]
pub mod whisper;

use anyhow::Result;
#[cfg(all(feature = "candle", target_os = "macos"))]
use candle_core::utils::metal_is_available;
#[cfg(feature = "candle")]
use candle_core::{Device, utils::cuda_is_available};
#[cfg(feature = "candle")]
use log::info;
#[cfg(feature = "candle")]
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::Mutex;

use stt_model::STTModel;
#[cfg(feature = "candle")]
use voxtral::VoxtralModel;
#[cfg(feature = "candle")]
use whisper::WhisperModel;

/// Whether the caller explicitly requested CPU execution or allows GPU selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DevicePreference {
    ForceCpu,
    Auto,
}

/// Select the best available compute device.
#[cfg(feature = "candle")]
pub fn select_device(preference: DevicePreference) -> Result<Device> {
    if preference == DevicePreference::ForceCpu {
        info!("Using CPU (forced by user)");
        return Ok(Device::Cpu);
    }
    #[cfg(target_os = "macos")]
    if metal_is_available() {
        info!("Using Metal device (Apple Silicon)");
        return Device::new_metal(0)
            .map_err(|e| anyhow::anyhow!("Failed to create Metal device: {e}"));
    }
    if cuda_is_available() {
        info!("Using CUDA device");
        return Device::new_cuda(0)
            .map_err(|e| anyhow::anyhow!("Failed to create CUDA device: {e}"));
    }
    info!("Using CPU (no GPU acceleration available)");
    Ok(Device::Cpu)
}

/// Find a model file by name within the list of cached paths.
/// Returns an error rather than panicking on non-UTF-8 or missing names.
#[cfg(feature = "candle")]
pub fn find_model_file<'a>(paths: &'a [PathBuf], filename: &str) -> Result<&'a PathBuf> {
    paths
        .iter()
        .find(|p| p.file_name().and_then(|n| n.to_str()) == Some(filename))
        .ok_or_else(|| anyhow::anyhow!("{filename} not found in model files"))
}

/// Deterministic transcription outcome used by tests in place of a loaded model.
#[cfg(test)]
#[derive(Debug, Clone)]
pub enum TestModelOutcome {
    Transcript(String),
    Failure(String),
    Panic,
}

#[cfg(test)]
impl TestModelOutcome {
    #[allow(
        clippy::panic,
        reason = "test stub must panic to exercise the spawn_blocking JoinError path"
    )]
    fn apply(&self) -> Result<String> {
        match self {
            Self::Transcript(text) => Ok(text.clone()),
            Self::Failure(message) => Err(anyhow::anyhow!(message.clone())),
            Self::Panic => std::panic::panic_any("test stub panic"),
        }
    }
}

#[cfg(feature = "candle")]
pub enum ModelInstance {
    Whisper(Box<WhisperModel>),
    Voxtral(Box<VoxtralModel>),
    #[cfg(test)]
    TestStub(TestModelOutcome),
}

#[cfg(feature = "candle")]
impl ModelInstance {
    /// Transcribe raw PCM audio samples.
    pub fn transcribe(&mut self, audio: &[f32], sample_rate: u32) -> Result<String> {
        match self {
            Self::Whisper(m) => m.transcribe_audio(audio, sample_rate),
            Self::Voxtral(m) => m.transcribe_audio(audio, sample_rate),
            #[cfg(test)]
            Self::TestStub(outcome) => outcome.apply(),
        }
    }
}

/// Load a model synchronously (blocking). Call from a `spawn_blocking` context.
#[cfg(feature = "candle")]
pub fn load_model_blocking(model: STTModel, preference: DevicePreference) -> Result<ModelInstance> {
    if model.is_voxtral() {
        let m = VoxtralModel::new(model, preference)?;
        Ok(ModelInstance::Voxtral(Box::new(m)))
    } else {
        let m = WhisperModel::new(model, preference)?;
        Ok(ModelInstance::Whisper(Box::new(m)))
    }
}

#[cfg(feature = "candle")]
pub type SharedModel = Arc<Mutex<ModelInstance>>;

#[cfg(not(feature = "candle"))]
pub enum ModelInstance {
    Disabled,
    #[cfg(test)]
    TestStub(TestModelOutcome),
}

#[cfg(not(feature = "candle"))]
impl ModelInstance {
    /// Transcribe raw PCM audio samples.
    pub fn transcribe(&mut self, _audio: &[f32], _sample_rate: u32) -> Result<String> {
        match self {
            Self::Disabled => Err(anyhow::anyhow!(
                "Model support is disabled. Rebuild with the `candle` feature enabled."
            )),
            #[cfg(test)]
            Self::TestStub(outcome) => outcome.apply(),
        }
    }
}

/// Load a model synchronously (blocking). Call from a `spawn_blocking` context.
#[cfg(not(feature = "candle"))]
pub fn load_model_blocking(
    _model: STTModel,
    _preference: DevicePreference,
) -> Result<ModelInstance> {
    Err(anyhow::anyhow!(
        "Model support is disabled. Rebuild with the `candle` feature enabled."
    ))
}

#[cfg(not(feature = "candle"))]
pub type SharedModel = Arc<Mutex<ModelInstance>>;

#[cfg(all(test, feature = "candle"))]
mod tests {
    use super::{DevicePreference, select_device};

    #[test]
    fn force_cpu_preference_selects_cpu() {
        let device = select_device(DevicePreference::ForceCpu).expect("CPU selection cannot fail");
        assert!(device.is_cpu());
    }
}
