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
    fn apply(&self) -> Result<String> {
        match self {
            Self::Transcript(text) => Ok(text.clone()),
            Self::Failure(message) => Err(anyhow::anyhow!(message.clone())),
            #[allow(
                clippy::panic,
                reason = "test stub must panic to exercise the spawn_blocking JoinError path"
            )]
            Self::Panic => std::panic::panic_any("test stub panic"),
        }
    }
}

pub enum ModelInstance {
    #[cfg(feature = "candle")]
    Whisper(Box<WhisperModel>),
    #[cfg(feature = "candle")]
    Voxtral(Box<VoxtralModel>),
    #[cfg(not(feature = "candle"))]
    Disabled,
    #[cfg(test)]
    TestStub(TestModelOutcome),
}

impl ModelInstance {
    /// Transcribe raw PCM audio samples.
    pub fn transcribe(&mut self, audio: &[f32], sample_rate: u32) -> Result<String> {
        #[cfg(feature = "candle")]
        {
            match self {
                Self::Whisper(m) => m.transcribe_audio(audio, sample_rate),
                Self::Voxtral(m) => m.transcribe_audio(audio, sample_rate),
                #[cfg(test)]
                Self::TestStub(outcome) => outcome.apply(),
            }
        }
        #[cfg(not(feature = "candle"))]
        {
            let _ = (audio, sample_rate);
            match self {
                Self::Disabled => Err(anyhow::anyhow!(
                    "Model support is disabled. Rebuild with the `candle` feature enabled."
                )),
                #[cfg(test)]
                Self::TestStub(outcome) => outcome.apply(),
            }
        }
    }
}

/// Load a model synchronously (blocking). Call from a `spawn_blocking` context.
pub fn load_model_blocking(model: STTModel, preference: DevicePreference) -> Result<ModelInstance> {
    #[cfg(feature = "candle")]
    {
        if model.is_voxtral() {
            let m = VoxtralModel::new(model, preference)?;
            return Ok(ModelInstance::Voxtral(Box::new(m)));
        }
        let m = WhisperModel::new(model, preference)?;
        Ok(ModelInstance::Whisper(Box::new(m)))
    }
    #[cfg(not(feature = "candle"))]
    {
        let _ = (model, preference);
        Err(anyhow::anyhow!(
            "Model support is disabled. Rebuild with the `candle` feature enabled."
        ))
    }
}

pub type SharedModel = Arc<Mutex<ModelInstance>>;

#[cfg(test)]
mod tests {
    use super::{DevicePreference, ModelInstance, TestModelOutcome, load_model_blocking};
    #[cfg(feature = "candle")]
    use super::{find_model_file, select_device};
    use crate::models::download::test_support::{
        captured_logs, clear_logs, install_log_capture, use_test_cache_dir,
    };
    use crate::models::stt_model::STTModel;
    use anyhow::{Result, anyhow};
    #[cfg(feature = "candle")]
    use std::path::PathBuf;

    #[cfg(feature = "candle")]
    #[test]
    fn force_cpu_preference_selects_cpu() -> Result<()> {
        let device = select_device(DevicePreference::ForceCpu)?;
        assert!(device.is_cpu());
        Ok(())
    }

    #[cfg(feature = "candle")]
    #[test]
    fn force_cpu_preference_logs_the_forced_choice() -> Result<()> {
        install_log_capture()?;
        clear_logs();
        let device = select_device(DevicePreference::ForceCpu)?;
        assert!(device.is_cpu());
        let logs = captured_logs();
        assert!(
            logs.iter()
                .any(|line| line.contains("Using CPU (forced by user)"))
        );
        Ok(())
    }

    #[cfg(feature = "candle")]
    #[test]
    fn auto_preference_does_not_log_a_forced_cpu_choice() -> Result<()> {
        install_log_capture()?;
        clear_logs();
        let _device = select_device(DevicePreference::Auto)?;
        let logs = captured_logs();
        assert!(!logs.iter().any(|line| line.contains("forced by user")));
        Ok(())
    }

    #[cfg(feature = "candle")]
    #[test]
    fn find_model_file_returns_the_named_path() -> Result<()> {
        let config = PathBuf::from("/cache/config.json");
        let tokenizer = PathBuf::from("/cache/tokenizer.json");
        let paths = [config, tokenizer.clone()];
        let found = find_model_file(&paths, "tokenizer.json")?;
        assert_eq!(found, &tokenizer);
        Ok(())
    }

    #[cfg(feature = "candle")]
    #[test]
    fn find_model_file_errors_when_the_name_is_missing() -> Result<()> {
        let paths = [PathBuf::from("/cache/config.json")];
        let Err(err) = find_model_file(&paths, "model.safetensors") else {
            return Err(anyhow!("expected missing model file error"));
        };
        assert!(
            err.to_string()
                .contains("model.safetensors not found in model files")
        );
        Ok(())
    }

    #[cfg(all(feature = "candle", unix))]
    #[test]
    fn find_model_file_errors_on_non_utf8_file_names() -> Result<()> {
        use std::os::unix::ffi::OsStrExt;
        let path = PathBuf::from(std::ffi::OsStr::from_bytes(b"config\xff.json"));
        let paths = [path];
        let Err(err) = find_model_file(&paths, "config.json") else {
            return Err(anyhow!("expected missing model file error"));
        };
        assert!(err.to_string().contains("config.json not found"));
        Ok(())
    }

    #[test]
    fn test_stub_transcript_dispatches_text() -> Result<()> {
        let mut instance = ModelInstance::TestStub(TestModelOutcome::Transcript("hello".into()));
        assert_eq!(instance.transcribe(&[], 16_000)?, "hello");
        Ok(())
    }

    #[test]
    fn test_stub_failure_dispatches_error() -> Result<()> {
        let mut instance = ModelInstance::TestStub(TestModelOutcome::Failure("boom".into()));
        let Err(err) = instance.transcribe(&[], 16_000) else {
            return Err(anyhow!("expected transcription failure"));
        };
        assert!(err.to_string().contains("boom"));
        Ok(())
    }

    #[test]
    fn test_stub_panic_dispatches_panic() {
        let mut instance = ModelInstance::TestStub(TestModelOutcome::Panic);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            instance.transcribe(&[], 16_000)
        }));
        assert!(result.is_err());
    }

    #[cfg(feature = "candle")]
    #[test]
    fn load_model_blocking_errors_when_model_files_are_missing() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let _guard = use_test_cache_dir(dir.path());
        let Err(err) = load_model_blocking(STTModel::WhisperTiny, DevicePreference::ForceCpu)
        else {
            return Err(anyhow!("model load must fail"));
        };
        assert!(err.to_string().contains("Model file not found"));
        Ok(())
    }

    #[cfg(not(feature = "candle"))]
    #[test]
    fn load_model_blocking_errors_when_candle_is_disabled() -> Result<()> {
        let Err(err) = load_model_blocking(STTModel::WhisperTiny, DevicePreference::ForceCpu)
        else {
            return Err(anyhow!("model load must fail"));
        };
        assert!(err.to_string().contains("Model support is disabled"));
        Ok(())
    }
}
