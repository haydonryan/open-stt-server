use anyhow::{Context, Result};
use byteorder::{LittleEndian, ReadBytesExt};
use candle_core::{Device, IndexOp, Tensor};
use candle_nn::{VarBuilder, ops::softmax};
use candle_transformers::models::whisper::{self as m, Config, audio};
use log::{debug, info, warn};
use std::io::Cursor;
use tokenizers::{DecodeOptions, Tokenizer};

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

fn flush_cache_enabled(flush: FlushMode) -> bool {
    flush == FlushMode::Enabled
}

impl Model {
    pub fn encoder_forward(&mut self, x: &Tensor, flush: FlushMode) -> candle_core::Result<Tensor> {
        match self {
            Self::Normal(m) => m.encoder.forward(x, flush_cache_enabled(flush)),
        }
    }

    pub fn decoder_forward(
        &mut self,
        x: &Tensor,
        xa: &Tensor,
        flush: FlushMode,
    ) -> candle_core::Result<Tensor> {
        match self {
            Self::Normal(m) => m.decoder.forward(x, xa, flush_cache_enabled(flush)),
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

        let tokenizer = tokenizers::from_file(tokenizer_path)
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
        #[allow(
            unsafe_code,
            reason = "mmap-backed safetensors require a documented immutability invariant for the VarBuilder lifetime"
        )]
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

        let audio = prepare_audio(audio_data, sample_rate)?;

        let mel = audio::pcm_to_mel(&self.config, &audio, &self.mel_filters);
        let mel_len = mel.len();
        let mel = Tensor::from_vec(
            mel,
            (
                1,
                self.config.num_mel_bins,
                mel_frame_count(mel_len, self.config.num_mel_bins),
            ),
            &self.device,
        )
        .context("Failed to create mel tensor")?;

        self.run_segmented(&mel)
    }

    fn run_segmented(&mut self, mel: &Tensor) -> Result<String> {
        let (_, _, content_frames) = mel.dims3()?;
        let mut all_text = Vec::new();

        for (seek, segment_size) in segment_bounds(content_frames) {
            let mel_segment = mel.narrow(2, seek, segment_size)?;
            let segment_result = self.decode_with_fallback(&mel_segment)?;

            if segment_text_is_kept(&segment_result) {
                all_text.push(segment_result);
            }
        }

        Ok(all_text.join(" ").trim().to_string())
    }

    fn decode_with_fallback(&mut self, mel_segment: &Tensor) -> Result<String> {
        let temperatures = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0];
        decode_with_fallback_results(&temperatures, |temperature| {
            self.decode_simple(mel_segment, temperature)
        })
    }

    fn decode_simple(&mut self, mel: &Tensor, temperature: f64) -> Result<String> {
        let audio_features = self.model.encoder_forward(mel, FlushMode::Enabled)?;

        let sample_len = decode_sample_len(self.config.max_target_positions);
        let mut tokens = vec![self.sot_token];

        if let Some(en_token) = self.tokenizer.token_to_id("<|en|>") {
            tokens.push(en_token);
        }

        tokens.push(self.transcribe_token);
        tokens.push(self.no_timestamps_token);

        for i in 0..sample_len {
            let tokens_t = Tensor::new(tokens.as_slice(), mel.device())?;
            let tokens_t = tokens_t.unsqueeze(0)?;
            let flush = decode_flush_mode(i);
            let ys = self
                .model
                .decoder_forward(&tokens_t, &audio_features, flush)?;

            let (_, seq_len, _) = ys.dims3()?;
            let logits = self
                .model
                .decoder_final_linear(&ys.i((..1, last_token_range(seq_len)))?)?
                .i(0)?
                .i(0)?;

            let logits = logits.broadcast_add(&self.suppress_tokens)?;

            let next_token = if temperature_needs_sampling(temperature) {
                let prs = softmax(&apply_temperature(&logits, temperature)?, 0)?;
                argmax(&prs.to_vec1()?)?
            } else {
                argmax(&logits.to_vec1()?)?
            };

            tokens.push(next_token);

            if should_stop_decoding(
                next_token,
                self.eot_token,
                tokens.len(),
                self.config.max_target_positions,
            ) {
                break;
            }
        }

        let text = self
            .tokenizer
            .decode(&tokens, &DecodeOptions::default())
            .map_err(|e| anyhow::anyhow!("Tokenizer decode error: {e}"))?;

        Ok(text.trim_start().to_string())
    }
}

fn prepare_audio(audio_data: &[f32], sample_rate: u32) -> Result<Vec<f32>> {
    prepare_audio_with(audio_data, sample_rate, |samples, from, to| {
        resample(samples, from, to, ResampleQuality::Fast)
    })
}

fn prepare_audio_with<F>(
    audio_data: &[f32],
    sample_rate: u32,
    mut resample_fn: F,
) -> Result<Vec<f32>>
where
    F: FnMut(&[f32], u32, u32) -> Result<Vec<f32>>,
{
    if sample_rate == SAMPLE_RATE {
        Ok(audio_data.to_vec())
    } else {
        warn!("Audio sample rate is {sample_rate}Hz, resampling to {SAMPLE_RATE}Hz");
        resample_fn(audio_data, sample_rate, SAMPLE_RATE)
    }
}

const fn mel_frame_count(mel_len: usize, num_mel_bins: usize) -> usize {
    mel_len / num_mel_bins
}

fn segment_bounds(content_frames: usize) -> Vec<(usize, usize)> {
    (0..content_frames)
        .step_by(MEL_FRAMES_PER_SEGMENT)
        .map(|seek| (seek, segment_size(content_frames, seek)))
        .collect()
}

fn segment_size(content_frames: usize, seek: usize) -> usize {
    usize::min(content_frames - seek, MEL_FRAMES_PER_SEGMENT)
}

fn segment_text_is_kept(text: &str) -> bool {
    !text.trim().is_empty()
}

const fn decode_sample_len(max_target_positions: usize) -> usize {
    max_target_positions / 2
}

const fn decode_flush_mode(index: usize) -> FlushMode {
    if index == 0 {
        FlushMode::Enabled
    } else {
        FlushMode::Disabled
    }
}

const fn last_token_range(seq_len: usize) -> std::ops::RangeFrom<usize> {
    seq_len - 1..
}

fn temperature_needs_sampling(temperature: f64) -> bool {
    temperature > 0f64
}

fn apply_temperature(logits: &Tensor, temperature: f64) -> candle_core::Result<Tensor> {
    logits / temperature
}

fn acceptable_decode(result: &str) -> bool {
    !result.trim().is_empty() && result.len() > 5
}

const fn is_final_temperature(index: usize, total: usize) -> bool {
    index == total - 1
}

fn decode_with_fallback_results<F>(temperatures: &[f64], mut decode: F) -> Result<String>
where
    F: FnMut(f64) -> Result<String>,
{
    for (i, &temperature) in temperatures.iter().enumerate() {
        match decode(temperature) {
            Ok(result) if acceptable_decode(&result) => {
                return Ok(result);
            }
            Ok(_) => {}
            Err(e) => {
                if is_final_temperature(i, temperatures.len()) {
                    return Err(e);
                }
            }
        }
    }

    Ok(String::new())
}

const fn should_stop_decoding(
    next_token: u32,
    eot_token: u32,
    tokens_len: usize,
    max_target_positions: usize,
) -> bool {
    next_token == eot_token || tokens_len > max_target_positions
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
    use super::{
        FlushMode, MEL_FRAMES_PER_SEGMENT, Model, SAMPLE_RATE, WhisperModel, acceptable_decode,
        apply_temperature, argmax, decode_flush_mode, decode_sample_len,
        decode_with_fallback_results, flush_cache_enabled, is_final_temperature, last_token_range,
        mel_frame_count, prepare_audio, prepare_audio_with, segment_bounds, segment_size,
        segment_text_is_kept, should_stop_decoding, temperature_needs_sampling,
    };
    use anyhow::{Result, anyhow};
    use candle_core::{DType, Device, Tensor};
    use candle_nn::VarBuilder;
    use candle_transformers::models::whisper::{self as m, Config};
    use tokenizers::Tokenizer;

    const HELLO_TOKEN: usize = 6;

    fn test_tokenizer() -> Result<Tokenizer> {
        let json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 1, "content": "<|startoftranscript|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 2, "content": "<|en|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 3, "content": "<|transcribe|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 4, "content": "<|notimestamps|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 5, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<unk>": 0,
                    "<|startoftranscript|>": 1,
                    "<|en|>": 2,
                    "<|transcribe|>": 3,
                    "<|notimestamps|>": 4,
                    "<|endoftext|>": 5,
                    "hello": 6,
                    "world": 7,
                    "bye": 8,
                    "zero": 9
                },
                "unk_token": "<unk>"
            }
        }"#;
        tokenizers::from_str(json).map_err(|e| anyhow!("failed to parse test tokenizer: {e}"))
    }

    fn test_whisper_model() -> Result<WhisperModel> {
        let device = Device::Cpu;
        let config = Config {
            num_mel_bins: 80,
            max_source_positions: 1500,
            d_model: 8,
            encoder_attention_heads: 2,
            encoder_layers: 1,
            vocab_size: 10,
            max_target_positions: 8,
            decoder_attention_heads: 2,
            decoder_layers: 1,
            suppress_tokens: Vec::new(),
        };
        let vb = VarBuilder::zeros(DType::F32, &device);
        let whisper = m::model::Whisper::load(&vb, config.clone())?;
        let tokenizer = test_tokenizer()?;
        let vocab_size = config.vocab_size;
        let suppress_tokens = Tensor::from_vec(
            (0..vocab_size)
                .map(|index| {
                    if index == HELLO_TOKEN {
                        0f32
                    } else {
                        f32::NEG_INFINITY
                    }
                })
                .collect::<Vec<_>>(),
            (vocab_size,),
            &device,
        )?;
        let lookup = |token: &str| {
            tokenizer
                .token_to_id(token)
                .ok_or_else(|| anyhow!("Missing token in test tokenizer: {token}"))
        };
        let sot_token = lookup(m::SOT_TOKEN)?;
        let transcribe_token = lookup(m::TRANSCRIBE_TOKEN)?;
        let eot_token = lookup(m::EOT_TOKEN)?;
        let no_timestamps_token = lookup(m::NO_TIMESTAMPS_TOKEN)?;
        let mel_filter_len = config.num_mel_bins * 201;

        Ok(WhisperModel {
            model: Model::Normal(whisper),
            tokenizer,
            device,
            config,
            mel_filters: vec![0f32; mel_filter_len],
            sot_token,
            transcribe_token,
            eot_token,
            no_timestamps_token,
            suppress_tokens,
        })
    }

    fn test_mel(frames: usize) -> Result<Tensor> {
        Ok(Tensor::zeros((1, 80, frames), DType::F32, &Device::Cpu)?)
    }

    #[test]
    fn flush_cache_enabled_maps_the_flush_mode() {
        assert!(flush_cache_enabled(FlushMode::Enabled));
        assert!(!flush_cache_enabled(FlushMode::Disabled));
    }

    #[test]
    fn encoder_forward_runs_the_encoder_and_reports_its_shape() -> Result<()> {
        let mut model = test_whisper_model()?;
        let features = model
            .model
            .encoder_forward(&test_mel(4)?, FlushMode::Enabled)?;
        assert_eq!(features.dims3()?, (1, 2, 8));
        Ok(())
    }

    #[test]
    fn decoder_forward_runs_the_decoder_and_reports_its_shape() -> Result<()> {
        let mut model = test_whisper_model()?;
        let features = model
            .model
            .encoder_forward(&test_mel(4)?, FlushMode::Enabled)?;
        let tokens = Tensor::new(&[1u32, 2u32, 3u32, 4u32], &Device::Cpu)?.unsqueeze(0)?;
        let hidden = model
            .model
            .decoder_forward(&tokens, &features, FlushMode::Enabled)?;
        assert_eq!(hidden.dims3()?, (1, 4, 8));
        Ok(())
    }

    #[test]
    fn decoder_final_linear_projects_to_the_vocabulary_size() -> Result<()> {
        let model = test_whisper_model()?;
        let hidden = Tensor::zeros((1, 1, 8), DType::F32, &Device::Cpu)?;
        let logits = model.model.decoder_final_linear(&hidden)?;
        assert_eq!(logits.dims3()?, (1, 1, 10));
        Ok(())
    }

    #[test]
    fn decode_simple_emits_only_unsuppressed_tokens_and_stops_at_the_target_length() -> Result<()> {
        let mut model = test_whisper_model()?;
        let text = model.decode_simple(&test_mel(4)?, 0.0)?;
        assert_eq!(text, "hello hello hello hello");
        Ok(())
    }

    #[test]
    fn decode_with_fallback_accepts_a_non_empty_long_decode() -> Result<()> {
        let mut model = test_whisper_model()?;
        let text = model.decode_with_fallback(&test_mel(4)?)?;
        assert_eq!(text, "hello hello hello hello");
        Ok(())
    }

    #[test]
    fn decode_with_fallback_results_returns_the_first_acceptable_decode() -> Result<()> {
        let result = decode_with_fallback_results(&[0.0, 0.2], |temperature| {
            Ok(if temperature > 0.0 {
                "hello!".to_string()
            } else {
                "hi".to_string()
            })
        })?;
        assert_eq!(result, "hello!");
        Ok(())
    }

    #[test]
    fn decode_with_fallback_results_returns_empty_when_all_decodes_are_unacceptable() -> Result<()>
    {
        let result = decode_with_fallback_results(&[0.0, 0.2], |_| Ok("hi".to_string()))?;
        assert_eq!(result, "");
        Ok(())
    }

    #[test]
    fn decode_with_fallback_results_returns_the_last_error() {
        let result =
            decode_with_fallback_results(&[0.0, 0.2], |_| Err(anyhow::anyhow!("decode failed")));
        assert!(result.is_err());
    }

    #[test]
    fn decode_with_fallback_results_continues_past_early_errors() -> Result<()> {
        let result = decode_with_fallback_results(&[0.0, 0.2], |temperature| {
            if temperature > 0.0 {
                Ok("hello!".to_string())
            } else {
                Err(anyhow::anyhow!("early decode failed"))
            }
        })?;
        assert_eq!(result, "hello!");
        Ok(())
    }

    #[test]
    fn run_segmented_decodes_segments_and_joins_kept_text() -> Result<()> {
        let mut model = test_whisper_model()?;
        let text = model.run_segmented(&test_mel(4)?)?;
        assert_eq!(text, "hello hello hello hello");
        Ok(())
    }

    #[test]
    fn transcribe_audio_prepares_mel_and_dispatches_to_segmented_decoding() -> Result<()> {
        let mut model = test_whisper_model()?;
        let audio = vec![0f32; 480];
        let text = model.transcribe_audio(&audio, SAMPLE_RATE)?;
        assert_eq!(text, "hello hello hello hello");
        Ok(())
    }

    #[test]
    fn prepare_audio_copies_samples_at_the_native_rate() -> Result<()> {
        let samples = vec![0.5, -0.5, 0.25, -0.25, 0.0, 1.0];
        let native = prepare_audio(&samples, SAMPLE_RATE)?;
        assert_eq!(native.len(), samples.len());
        assert!(
            native
                .iter()
                .zip(&samples)
                .all(|(resampled, original)| resampled.to_bits() == original.to_bits())
        );
        Ok(())
    }

    #[test]
    fn prepare_audio_resamples_samples_at_other_rates() -> Result<()> {
        let samples = vec![0.5, -0.5, 0.25, -0.25, 0.0, 1.0];
        let resampled = prepare_audio(&samples, 8_000)?;
        assert!(resampled.len() > samples.len());
        Ok(())
    }

    #[test]
    fn prepare_audio_with_uses_the_native_copy_without_resampling() -> Result<()> {
        let samples = vec![0.5, -0.5];
        let result = prepare_audio_with(&samples, SAMPLE_RATE, |_, _, _| Ok(vec![9.0]))?;
        assert_eq!(result.len(), samples.len());
        assert_eq!(result[0].to_bits(), 0.5f32.to_bits());
        assert_eq!(result[1].to_bits(), (-0.5f32).to_bits());
        Ok(())
    }

    #[test]
    fn prepare_audio_with_resamples_through_the_callback_at_other_rates() -> Result<()> {
        let samples = vec![0.5, -0.5];
        let result = prepare_audio_with(&samples, 8_000, |_, from, to| {
            assert_eq!(from, 8_000);
            assert_eq!(to, SAMPLE_RATE);
            Ok(vec![9.0])
        })?;
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].to_bits(), 9.0f32.to_bits());
        Ok(())
    }

    #[test]
    fn mel_frame_count_divides_the_flat_mel_length_by_the_bin_count() {
        assert_eq!(mel_frame_count(160, 80), 2);
        assert_eq!(mel_frame_count(240_000, 80), 3000);
    }

    #[test]
    fn segment_bounds_covers_each_segment_start_and_length() {
        assert_eq!(segment_bounds(4), vec![(0, 4)]);
        assert_eq!(segment_bounds(3000), vec![(0, MEL_FRAMES_PER_SEGMENT)]);
        assert_eq!(
            segment_bounds(6000),
            vec![(0, MEL_FRAMES_PER_SEGMENT), (3000, MEL_FRAMES_PER_SEGMENT)]
        );
        assert_eq!(segment_bounds(0), Vec::<(usize, usize)>::new());
    }

    #[test]
    fn segment_size_caps_the_remaining_frames_at_the_segment_length() {
        assert_eq!(segment_size(3000, 1000), 2000);
        assert_eq!(segment_size(3000, 0), MEL_FRAMES_PER_SEGMENT);
        assert_eq!(segment_size(500, 400), 100);
    }

    #[test]
    fn segment_text_is_kept_only_for_non_blank_text() {
        assert!(segment_text_is_kept("hello"));
        assert!(segment_text_is_kept(" hello "));
        assert!(!segment_text_is_kept(""));
        assert!(!segment_text_is_kept("   "));
    }

    #[test]
    fn decode_sample_len_halves_the_target_position_limit() {
        assert_eq!(decode_sample_len(8), 4);
        assert_eq!(decode_sample_len(5), 2);
    }

    #[test]
    fn decode_flush_mode_enables_the_cache_flush_only_at_the_first_token() {
        assert_eq!(decode_flush_mode(0), FlushMode::Enabled);
        assert_eq!(decode_flush_mode(1), FlushMode::Disabled);
        assert_eq!(decode_flush_mode(3), FlushMode::Disabled);
    }

    #[test]
    fn last_token_range_selects_the_final_decoder_position() {
        assert_eq!(last_token_range(4).start, 3);
        assert_eq!(last_token_range(1).start, 0);
        assert_eq!(last_token_range(8).start, 7);
    }

    #[test]
    fn temperature_needs_sampling_only_above_zero() {
        assert!(temperature_needs_sampling(0.1));
        assert!(!temperature_needs_sampling(0.0));
        assert!(!temperature_needs_sampling(-0.1));
    }

    #[test]
    fn apply_temperature_divides_logits_by_the_temperature() -> Result<()> {
        let logits = Tensor::new(&[2.0f32, 4.0f32], &Device::Cpu)?;
        let scaled = apply_temperature(&logits, 2.0)?;
        let values = scaled.to_vec1::<f32>()?;
        assert_eq!(values.len(), 2);
        assert_eq!(values[0].to_bits(), 1.0f32.to_bits());
        assert_eq!(values[1].to_bits(), 2.0f32.to_bits());
        Ok(())
    }

    #[test]
    fn acceptable_decode_requires_non_blank_text_longer_than_five_chars() {
        assert!(!acceptable_decode(""));
        assert!(!acceptable_decode("      "));
        assert!(!acceptable_decode("hello"));
        assert!(acceptable_decode("hello!"));
        assert!(acceptable_decode(" hello "));
    }

    #[test]
    fn is_final_temperature_only_matches_the_last_index() {
        assert!(is_final_temperature(5, 6));
        assert!(!is_final_temperature(4, 6));
        assert!(!is_final_temperature(0, 6));
    }

    #[test]
    fn should_stop_decoding_checks_eot_and_the_target_length() {
        assert!(should_stop_decoding(5, 5, 4, 8));
        assert!(!should_stop_decoding(6, 5, 4, 8));
        assert!(!should_stop_decoding(6, 5, 8, 8));
        assert!(should_stop_decoding(6, 5, 9, 8));
    }

    #[test]
    fn argmax_selects_highest_scoring_token() -> Result<()> {
        assert_eq!(argmax(&[0.1, 0.9, 0.4])?, 1);
        assert_eq!(argmax(&[0.9, 0.1, 0.4])?, 0);
        assert_eq!(argmax(&[0.1, 0.4, 0.9])?, 2);
        Ok(())
    }

    #[test]
    fn argmax_errors_on_empty_logits() {
        assert!(argmax(&[]).is_err());
    }
}
