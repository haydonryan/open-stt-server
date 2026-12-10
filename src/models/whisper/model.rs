use anyhow::{Context, Result};
use byteorder::{LittleEndian, ReadBytesExt};
use candle_core::{Device, IndexOp, Tensor};
use candle_nn::{VarBuilder, ops::softmax};
use candle_transformers::models::whisper::{self as m, Config, audio};
use log::{debug, info, warn};
use std::io::Cursor;
use tokenizers::Tokenizer;

use crate::models::DevicePreference;
use crate::models::audio_utils::{ResampleQuality, resample};
use crate::models::stt_model::STTModel;

const SAMPLE_RATE: u32 = 16000;
/// Mel frames per 30-second Whisper segment (100 frames/s × 30 s).
const MEL_FRAMES_PER_SEGMENT: usize = 3000;

pub enum Model {
    Normal(m::model::Whisper),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlushMode {
    Enabled,
    Disabled,
}

impl Model {
    pub fn encoder_forward(&mut self, x: &Tensor, flush: FlushMode) -> candle_core::Result<Tensor> {
        match self {
            Self::Normal(m) => m.encoder.forward(x, flush == FlushMode::Enabled),
        }
    }

    pub fn decoder_forward(
        &mut self,
        x: &Tensor,
        xa: &Tensor,
        flush: FlushMode,
    ) -> candle_core::Result<Tensor> {
        match self {
            Self::Normal(m) => m.decoder.forward(x, xa, flush == FlushMode::Enabled),
        }
    }

    pub fn decoder_final_linear(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        match self {
            Self::Normal(m) => m.decoder.final_linear(x),
        }
    }
}

pub struct WhisperModel {
    model: Model,
    tokenizer: Tokenizer,
    device: Device,
    config: Config,
    mel_filters: Vec<f32>,
    sot_token: u32,
    transcribe_token: u32,
    eot_token: u32,
    no_timestamps_token: u32,
    suppress_tokens: Tensor,
}

impl WhisperModel {
    #[allow(
        unsafe_code,
        reason = "mmap-backed safetensors require a documented immutability invariant for the VarBuilder lifetime"
    )]
    pub fn new(stt_model: STTModel, preference: DevicePreference) -> Result<Self> {
        info!("Loading Whisper {stt_model:?} model...");

        let device = crate::models::select_device(preference)?;

        let file_paths = crate::models::download::get_model_file_paths(stt_model)?;

        let config_path = crate::models::find_model_file(&file_paths, "config.json")?;
        let tokenizer_path = crate::models::find_model_file(&file_paths, "tokenizer.json")?;
        let weights_path = crate::models::find_model_file(&file_paths, "model.safetensors")?;

        let config_str =
            std::fs::read_to_string(config_path).context("Failed to read config file")?;
        let config: Config = serde_json::from_str(&config_str).context("Failed to parse config")?;

        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {e}"))?;

        let mel_bytes = match config.num_mel_bins {
            80 => include_bytes!("../data/melfilters.bytes").as_slice(),
            128 => include_bytes!("../data/melfilters128.bytes").as_slice(),
            nmel => return Err(anyhow::anyhow!("unexpected num_mel_bins {nmel}")),
        };
        let mut mel_filters = vec![0f32; mel_bytes.len() / 4];
        let mut cursor = Cursor::new(mel_bytes);
        cursor.read_f32_into::<LittleEndian>(&mut mel_filters)?;

        info!("Loading model weights...");
        // SAFETY: `from_mmaped_safetensors` requires the mapped weights file to stay
        // immutable for the `VarBuilder` lifetime; weights are read-only cache files.
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[weights_path], m::DTYPE, &device)
                .context("Failed to load model weights")?
        };

        let model = Model::Normal(
            m::model::Whisper::load(&vb, config.clone())
                .context("Failed to create Whisper model")?,
        );

        let lookup = |tok: &str| {
            tokenizer
                .token_to_id(tok)
                .ok_or_else(|| anyhow::anyhow!("Missing token in tokenizer: {tok}"))
        };
        let sot_token = lookup(m::SOT_TOKEN)?;
        let transcribe_token = lookup(m::TRANSCRIBE_TOKEN)?;
        let eot_token = lookup(m::EOT_TOKEN)?;
        let no_timestamps_token = lookup(m::NO_TIMESTAMPS_TOKEN)?;

        let vocab_size =
            u32::try_from(config.vocab_size).context("vocab_size does not fit in u32")?;
        let suppress_tokens: Vec<f32> = (0..vocab_size)
            .map(|i| {
                if config.suppress_tokens.contains(&i) {
                    f32::NEG_INFINITY
                } else {
                    0f32
                }
            })
            .collect();
        let suppress_tokens = Tensor::new(suppress_tokens.as_slice(), &device)
            .context("Failed to build suppress_tokens tensor")?;

        info!("Whisper model loaded successfully on {device:?}");

        Ok(Self {
            model,
            tokenizer,
            device,
            config,
            mel_filters,
            sot_token,
            transcribe_token,
            eot_token,
            no_timestamps_token,
            suppress_tokens,
        })
    }

    pub fn transcribe_audio(&mut self, audio_data: &[f32], sample_rate: u32) -> Result<String> {
        debug!("Transcribing audio with sample rate {sample_rate}Hz");

        let audio = if sample_rate == SAMPLE_RATE {
            audio_data.to_vec()
        } else {
            warn!("Audio sample rate is {sample_rate}Hz, resampling to {SAMPLE_RATE}Hz");
            resample(audio_data, sample_rate, SAMPLE_RATE, ResampleQuality::Fast)?
        };

        let mel = audio::pcm_to_mel(&self.config, &audio, &self.mel_filters);
        let mel_len = mel.len();
        let mel = Tensor::from_vec(
            mel,
            (
                1,
                self.config.num_mel_bins,
                mel_len / self.config.num_mel_bins,
            ),
            &self.device,
        )
        .context("Failed to create mel tensor")?;

        self.run_segmented(&mel)
    }

    fn run_segmented(&mut self, mel: &Tensor) -> Result<String> {
        let (_, _, content_frames) = mel.dims3()?;
        let mut seek = 0;
        let mut all_text = Vec::new();

        while seek < content_frames {
            let segment_size = usize::min(content_frames - seek, MEL_FRAMES_PER_SEGMENT);
            let mel_segment = mel.narrow(2, seek, segment_size)?;
            let segment_result = self.decode_with_fallback(&mel_segment)?;

            if !segment_result.trim().is_empty() {
                all_text.push(segment_result);
            }

            seek += segment_size;
        }

        Ok(all_text.join(" ").trim().to_string())
    }

    fn decode_with_fallback(&mut self, mel_segment: &Tensor) -> Result<String> {
        let temperatures = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0];

        for (i, &temperature) in temperatures.iter().enumerate() {
            match self.decode_simple(mel_segment, temperature) {
                Ok(result) if !result.trim().is_empty() && result.len() > 5 => {
                    return Ok(result);
                }
                Ok(_) => {}
                Err(e) => {
                    if i == temperatures.len() - 1 {
                        return Err(e);
                    }
                }
            }
        }

        Ok(String::new())
    }

    fn decode_simple(&mut self, mel: &Tensor, temperature: f64) -> Result<String> {
        let audio_features = self.model.encoder_forward(mel, FlushMode::Enabled)?;

        let sample_len = self.config.max_target_positions / 2;
        let mut tokens = vec![self.sot_token];

        if let Some(en_token) = self.tokenizer.token_to_id("<|en|>") {
            tokens.push(en_token);
        }

        tokens.push(self.transcribe_token);
        tokens.push(self.no_timestamps_token);

        for i in 0..sample_len {
            let tokens_t = Tensor::new(tokens.as_slice(), mel.device())?;
            let tokens_t = tokens_t.unsqueeze(0)?;
            let flush = if i == 0 {
                FlushMode::Enabled
            } else {
                FlushMode::Disabled
            };
            let ys = self
                .model
                .decoder_forward(&tokens_t, &audio_features, flush)?;

            let (_, seq_len, _) = ys.dims3()?;
            let logits = self
                .model
                .decoder_final_linear(&ys.i((..1, seq_len - 1..))?)?
                .i(0)?
                .i(0)?;

            let logits = logits.broadcast_add(&self.suppress_tokens)?;

            let next_token = if temperature > 0f64 {
                let prs = softmax(&(&logits / temperature)?, 0)?;
                argmax(&prs.to_vec1()?)?
            } else {
                argmax(&logits.to_vec1()?)?
            };

            tokens.push(next_token);

            if next_token == self.eot_token || tokens.len() > self.config.max_target_positions {
                break;
            }
        }

        let text = self
            .tokenizer
            .decode(&tokens, true)
            .map_err(|e| anyhow::anyhow!("Tokenizer decode error: {e}"))?;

        Ok(text.trim_start().to_string())
    }
}

/// Return the index of the maximum value in a float slice as a token id.
fn argmax(v: &[f32]) -> Result<u32> {
    let (index, _) = v
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .ok_or_else(|| anyhow::anyhow!("cannot select a token from empty logits"))?;
    u32::try_from(index).context("token index does not fit u32")
}

#[cfg(test)]
mod tests {
    use super::argmax;

    #[test]
    fn argmax_selects_highest_scoring_token() {
        assert_eq!(argmax(&[0.1, 0.9, 0.4]).unwrap(), 1);
    }

    #[test]
    fn argmax_errors_on_empty_logits() {
        assert!(argmax(&[]).is_err());
    }
}
