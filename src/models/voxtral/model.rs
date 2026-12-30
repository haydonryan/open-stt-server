use std::path::PathBuf;

use anyhow::{Context, Error, Result};
use byteorder::{LittleEndian, ReadBytesExt};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::voxtral::{
    VoxtralCache, VoxtralConfig, VoxtralEncoderConfig, VoxtralForConditionalGeneration,
    VoxtralGenerationConfig, VoxtralLlamaConfig, audio,
};
use log::{debug, info, warn};
use std::io::Cursor;
use tekken::Tekkenizer;

use crate::models::DevicePreference;
use crate::models::audio_utils::{ResampleQuality, resample};
use crate::models::stt_model::STTModel;

const SAMPLE_RATE: u32 = 16000;

// Audio chunking
/// 30 seconds at 16 kHz
const CHUNK_SIZE: usize = 480_000;
/// Mel-frame tokens produced per 30-second audio chunk
const TOKENS_PER_CHUNK: usize = 375;
/// Number of mel frequency bins expected by the audio encoder
const MEL_BINS: usize = 128;

// Voxtral prompt template token IDs
const TOKEN_BOS: u32 = 1;
const TOKEN_INST_BEGIN: u32 = 3;
const TOKEN_BEGIN_AUDIO: u32 = 25;
const TOKEN_INST_END: u32 = 4;
const TOKEN_LANG: u32 = 9909;
const TOKEN_COLON: u32 = 1058;
const TOKEN_EN: u32 = 1262;
const TOKEN_TRANSCRIBE: u32 = 34;

pub struct VoxtralModel {
    model: VoxtralForConditionalGeneration,
    tokenizer: Tekkenizer,
    device: Device,
    audio_token_id: usize,
    mel_filters: Vec<f32>,
    cache: VoxtralCache,
}

impl VoxtralModel {
    pub fn new(stt_model: STTModel, preference: DevicePreference) -> Result<Self> {
        info!("Loading Voxtral {stt_model:?} model...");

        let device = crate::models::select_device(preference)?;

        let file_paths = crate::models::download::get_model_file_paths(stt_model)?;

        let config_path = crate::models::find_model_file(&file_paths, "config.json")?;
        let tokenizer_path = crate::models::find_model_file(&file_paths, "tekken.json")?;

        let safetensors_files: Vec<PathBuf> = file_paths
            .iter()
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
            .cloned()
            .collect();

        info!("Loading model configuration...");
        let config = load_model_config(config_path)?;

        info!(
            "Loading model weights ({} files)...",
            safetensors_files.len()
        );
        let vb = load_model_weights(&safetensors_files, &device)?;

        info!("Creating Voxtral model...");
        let model = VoxtralForConditionalGeneration::new(&config, vb)?;

        info!("Loading tokenizer...");
        let tokenizer = Tekkenizer::from_file(tokenizer_path).map_err(Error::msg)?;
        debug!("Loaded tokenizer");

        let cache = VoxtralCache::new(true, DType::F16, &config.text_config, &device)?;

        let audio_token_id = config.audio_token_id;

        let mel_filters = load_mel_filters()?;

        info!("Voxtral model loaded successfully on {device:?}");

        Ok(Self {
            model,
            tokenizer,
            device,
            audio_token_id,
            mel_filters,
            cache,
        })
    }

    pub fn transcribe_audio(&self, audio_data: &[f32], sample_rate: u32) -> Result<String> {
        let audio = prepare_audio(audio_data, sample_rate)?;
        let padded_audio = pad_audio_to_chunks(audio);

        let audio_features =
            audio::extract_features(&padded_audio, &self.mel_filters, &self.device)?;

        let result = transcribe_with_voxtral(
            &self.model,
            &self.tokenizer,
            &audio_features,
            self.audio_token_id,
            &self.device,
            &self.cache.clone(),
        )?;

        Ok(result)
    }
}

fn load_mel_filters() -> Result<Vec<f32>> {
    let mel_bytes = include_bytes!("../data/melfilters128.bytes");
    let mut mel_filters = vec![0f32; mel_bytes.len() / 4];
    let mut cursor = Cursor::new(mel_bytes);
    cursor.read_f32_into::<LittleEndian>(&mut mel_filters)?;
    Ok(mel_filters)
}

fn prepare_audio(audio_data: &[f32], sample_rate: u32) -> Result<Vec<f32>> {
    if sample_rate == SAMPLE_RATE {
        Ok(audio_data.to_vec())
    } else {
        warn!("Audio sample rate is {sample_rate}Hz, resampling to {SAMPLE_RATE}Hz");
        resample(audio_data, sample_rate, SAMPLE_RATE, ResampleQuality::Fast)
    }
}

fn pad_audio_to_chunks(mut audio: Vec<f32>) -> Vec<f32> {
    if !audio.len().is_multiple_of(CHUNK_SIZE) {
        let target_samples = ((audio.len() / CHUNK_SIZE) + 1) * CHUNK_SIZE;
        audio.resize(target_samples, 0.0);
    }
    audio
}

fn build_input_tokens(batch_size: usize, audio_token_id: u32) -> Vec<u32> {
    let mut input_tokens = Vec::new();
    input_tokens.push(TOKEN_BOS);
    input_tokens.push(TOKEN_INST_BEGIN);
    input_tokens.push(TOKEN_BEGIN_AUDIO);

    let num_audio_tokens = batch_size * TOKENS_PER_CHUNK;
    for _ in 0..num_audio_tokens {
        input_tokens.push(audio_token_id);
    }

    input_tokens.push(TOKEN_INST_END);
    input_tokens.push(TOKEN_LANG);
    input_tokens.push(TOKEN_COLON);
    input_tokens.push(TOKEN_EN);
    input_tokens.push(TOKEN_TRANSCRIBE);

    input_tokens
}

fn generated_token_suffix(generated_tokens: &[u32], input_len: usize) -> &[u32] {
    if generated_tokens.len() > input_len {
        &generated_tokens[input_len..]
    } else {
        generated_tokens
    }
}

fn transcribe_with_voxtral(
    model: &VoxtralForConditionalGeneration,
    tokenizer: &Tekkenizer,
    audio_features: &Tensor,
    audio_token_id: usize,
    device: &Device,
    cache: &VoxtralCache,
) -> Result<String> {
    let audio_dims = audio_features.dims();
    if audio_dims.len() != 3 {
        return Err(anyhow::anyhow!(
            "Audio features must be 3D tensor, got shape: {audio_dims:?}"
        ));
    }
    if audio_dims[1] != MEL_BINS {
        return Err(anyhow::anyhow!(
            "Audio features must have {MEL_BINS} mel bins, got {}",
            audio_dims[1]
        ));
    }

    let audio_token_id =
        u32::try_from(audio_token_id).context("Audio token id does not fit in u32")?;
    let input_tokens = build_input_tokens(audio_features.dim(0)?, audio_token_id);

    let input_len = input_tokens.len();
    let input_ids = Tensor::new(input_tokens, device)?.unsqueeze(0)?;

    let config = VoxtralGenerationConfig {
        max_new_tokens: 1000,
        temperature: 0.0,
        top_p: None,
        device: device.clone(),
        cache: Some(cache.clone()),
    };

    let generated_tokens = model
        .generate(&input_ids, Some(audio_features), config)
        .map_err(|e| anyhow::anyhow!("Failed to generate tokens: {e}"))?;

    let new_tokens = generated_token_suffix(&generated_tokens, input_len);

    let decoded_text = tokenizer
        .decode(new_tokens, tekken::SpecialTokenPolicy::Ignore)
        .map_err(|e| anyhow::anyhow!("Failed to decode tokens: {e}"))?;

    let transcription = post_process_transcription(&decoded_text).unwrap_or(decoded_text);

    Ok(transcription)
}

fn post_process_transcription(text: &str) -> Option<String> {
    let mut cleaned = text.trim().to_string();

    if cleaned.starts_with("\"'") || cleaned.starts_with("'\"") {
        cleaned = cleaned
            .trim_start_matches("\"'")
            .trim_start_matches("'\"")
            .trim()
            .to_string();
    }

    if cleaned.starts_with('\'') {
        cleaned = cleaned[1..].trim().to_string();
    }

    cleaned = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");

    cleaned = cleaned.replace(" \"' ", " ").replace(" '\" ", " ");

    if cleaned == "." || cleaned.trim().is_empty() {
        return None;
    }

    cleaned = cleaned
        .trim_end_matches('\'')
        .trim_end_matches('"')
        .to_string();

    Some(cleaned)
}

fn load_model_weights<'a>(model_files: &'a [PathBuf], device: &Device) -> Result<VarBuilder<'a>> {
    let dtype = DType::F16;
    info!("Loading {} safetensors files...", model_files.len());
    #[allow(
        unsafe_code,
        reason = "mmap-backed safetensors require a documented immutability invariant for the VarBuilder lifetime"
    )]
    // SAFETY: `from_mmaped_safetensors` requires the mapped weights files to stay
    // immutable for the `VarBuilder` lifetime; weights are read-only cache files.
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(model_files, dtype, device)? };
    Ok(vb)
}

fn get_usize(json: &serde_json::Value, key: &str, default: usize) -> usize {
    json.get(key)
        .and_then(serde_json::Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(default)
}

fn get_f64(json: &serde_json::Value, key: &str, default: f64) -> f64 {
    json.get(key)
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(default)
}

fn get_f32(json: &serde_json::Value, key: &str, default: f32) -> f32 {
    json.get(key)
        .and_then(|value| serde_json::from_value::<f32>(value.clone()).ok())
        .unwrap_or(default)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BoolDefault {
    True,
    False,
}

fn get_bool(json: &serde_json::Value, key: &str, default: BoolDefault) -> bool {
    json.get(key)
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(default == BoolDefault::True)
}

fn get_str(json: &serde_json::Value, key: &str, default: &str) -> String {
    json.get(key)
        .and_then(serde_json::Value::as_str)
        .unwrap_or(default)
        .to_string()
}

fn load_model_config(config_file: &PathBuf) -> Result<VoxtralConfig> {
    let config_str = std::fs::read_to_string(config_file)?;
    let json: serde_json::Value =
        serde_json::from_str(&config_str).context("Failed to parse config.json")?;

    let audio_token_id = get_usize(&json, "audio_token_id", 24);
    let audio_config = parse_audio_config(&json)?;
    let text_config = parse_text_config(&json)?;
    let projector_hidden_act = get_str(&json, "projector_hidden_act", "gelu");

    Ok(VoxtralConfig {
        audio_config,
        text_config,
        audio_token_id,
        projector_hidden_act,
    })
}

fn parse_audio_config(json: &serde_json::Value) -> Result<VoxtralEncoderConfig> {
    let audio_json = json
        .get("audio_config")
        .ok_or_else(|| anyhow::anyhow!("Missing audio_config in configuration"))?;

    Ok(VoxtralEncoderConfig {
        vocab_size: get_usize(audio_json, "vocab_size", 51866),
        hidden_size: get_usize(audio_json, "hidden_size", 1280),
        num_hidden_layers: get_usize(audio_json, "num_hidden_layers", 32),
        num_attention_heads: get_usize(audio_json, "num_attention_heads", 20),
        num_key_value_heads: get_usize(audio_json, "num_key_value_heads", 20),
        intermediate_size: get_usize(audio_json, "intermediate_size", 5120),
        dropout: get_f64(audio_json, "dropout", 0.0),
        attention_dropout: get_f64(audio_json, "attention_dropout", 0.0),
        activation_dropout: get_f64(audio_json, "activation_dropout", 0.0),
        activation_function: get_str(audio_json, "activation_function", "gelu"),
        max_source_positions: get_usize(audio_json, "max_source_positions", 1500),
        layerdrop: get_f64(audio_json, "layerdrop", 0.0),
        initializer_range: get_f64(audio_json, "initializer_range", 0.02),
        scale_embedding: get_bool(audio_json, "scale_embedding", BoolDefault::False),
        num_mel_bins: get_usize(audio_json, "num_mel_bins", 128),
        head_dim: get_usize(audio_json, "head_dim", 64),
    })
}

const USE_FLASH_ATTN: bool = cfg!(feature = "flash-attn");

fn parse_text_config(json: &serde_json::Value) -> Result<VoxtralLlamaConfig> {
    let text_json = json
        .get("text_config")
        .ok_or_else(|| anyhow::anyhow!("Missing text_config in configuration"))?;

    Ok(VoxtralLlamaConfig {
        vocab_size: get_usize(text_json, "vocab_size", 131_072),
        hidden_size: get_usize(text_json, "hidden_size", 3072),
        intermediate_size: get_usize(text_json, "intermediate_size", 8192),
        num_hidden_layers: get_usize(text_json, "num_hidden_layers", 30),
        num_attention_heads: get_usize(text_json, "num_attention_heads", 32),
        num_key_value_heads: get_usize(text_json, "num_key_value_heads", 8),
        head_dim: text_json
            .get("head_dim")
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| usize::try_from(v).ok()),
        rms_norm_eps: get_f64(text_json, "rms_norm_eps", 1e-5),
        rope_theta: get_f32(text_json, "rope_theta", 100_000_000.0),
        max_position_embeddings: get_usize(text_json, "max_position_embeddings", 131_072),
        use_flash_attn: USE_FLASH_ATTN,
        tie_word_embeddings: get_bool(text_json, "attention_bias", BoolDefault::False),
    })
}

#[cfg(test)]
mod tests {
    use super::{
        BoolDefault, CHUNK_SIZE, MEL_BINS, SAMPLE_RATE, TOKEN_BEGIN_AUDIO, TOKEN_BOS, TOKEN_COLON,
        TOKEN_EN, TOKEN_INST_BEGIN, TOKEN_INST_END, TOKEN_LANG, TOKEN_TRANSCRIBE, TOKENS_PER_CHUNK,
        VoxtralModel, build_input_tokens, generated_token_suffix, get_bool, get_f64, get_str,
        get_usize, load_mel_filters, load_model_config, load_model_weights, pad_audio_to_chunks,
        parse_audio_config, parse_text_config, post_process_transcription, prepare_audio,
        transcribe_with_voxtral,
    };
    use anyhow::{Result, anyhow};
    use candle_core::{DType, Device, Tensor};
    use candle_nn::VarBuilder;
    use candle_transformers::models::voxtral::{
        VoxtralCache, VoxtralConfig, VoxtralEncoderConfig, VoxtralForConditionalGeneration,
        VoxtralLlamaConfig,
    };
    use serde_json::json;
    use tekken::Tekkenizer;
    use tekken::config::{TokenInfo, TokenizerVersion};

    fn test_voxtral_parts() -> Result<(
        VoxtralForConditionalGeneration,
        Tekkenizer,
        VoxtralCache,
        Device,
    )> {
        let device = Device::Cpu;
        let audio_config = VoxtralEncoderConfig {
            vocab_size: 8,
            hidden_size: 8,
            intermediate_size: 8,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 4,
            scale_embedding: false,
            activation_function: "gelu".to_string(),
            num_mel_bins: 64,
            max_source_positions: 8,
            initializer_range: 0.02,
            attention_dropout: 0.0,
            dropout: 0.0,
            layerdrop: 0.0,
            activation_dropout: 0.0,
        };
        let text_config = VoxtralLlamaConfig {
            hidden_size: 8,
            intermediate_size: 8,
            vocab_size: 8,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: Some(4),
            use_flash_attn: false,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            max_position_embeddings: 8,
            tie_word_embeddings: false,
        };
        let config = VoxtralConfig {
            audio_config,
            text_config,
            audio_token_id: 24,
            projector_hidden_act: "gelu".to_string(),
        };
        let vb = VarBuilder::zeros(DType::F32, &device);
        let model = VoxtralForConditionalGeneration::new(&config, vb)?;
        let cache = VoxtralCache::new(true, DType::F32, &config.text_config, &device)?;
        let tokenizer = Tekkenizer::new(
            vec![TokenInfo {
                rank: 0,
                token_bytes: "AA==".to_string(),
                token_str: None,
            }],
            &Vec::new(),
            r"\S+",
            1,
            0,
            TokenizerVersion::V7,
            None,
        )?;
        Ok((model, tokenizer, cache, device))
    }

    #[test]
    fn get_usize_reads_explicit_value_and_defaults_missing_keys() {
        assert_eq!(get_usize(&json!({"layers": 42}), "layers", 7), 42);
        assert_eq!(get_usize(&json!({}), "layers", 7), 7);
        assert_eq!(get_usize(&json!({"layers": "42"}), "layers", 7), 7);
    }

    #[test]
    fn get_f64_reads_explicit_value_and_defaults_missing_keys() {
        assert_eq!(get_f64(&json!({"dropout": 0.25}), "dropout", 2.5), 0.25);
        assert_eq!(get_f64(&json!({}), "dropout", 2.5), 2.5);
        assert_eq!(get_f64(&json!({"dropout": "0.25"}), "dropout", 2.5), 2.5);
    }

    #[test]
    fn get_str_reads_explicit_value_and_defaults_missing_keys() {
        assert_eq!(get_str(&json!({"act": "relu"}), "act", "gelu"), "relu");
        assert_eq!(get_str(&json!({}), "act", "gelu"), "gelu");
        assert_eq!(get_str(&json!({"act": 1}), "act", "gelu"), "gelu");
    }

    #[test]
    fn get_bool_reads_explicit_json_value() {
        assert!(get_bool(&json!({"flag": true}), "flag", BoolDefault::False));
        assert!(!get_bool(
            &json!({"flag": false}),
            "flag",
            BoolDefault::True
        ));
    }

    #[test]
    fn get_bool_maps_enum_defaults_when_key_is_missing() {
        assert!(get_bool(&json!({}), "flag", BoolDefault::True));
        assert!(!get_bool(&json!({}), "flag", BoolDefault::False));
    }

    #[test]
    fn load_mel_filters_reads_the_128_bin_filter_table() -> Result<()> {
        let filters = load_mel_filters()?;
        assert_eq!(filters.len(), MEL_BINS * 201);
        assert!(filters.iter().any(|&value| value != 0.0));
        Ok(())
    }

    #[test]
    fn prepare_audio_copies_samples_at_the_native_rate() -> Result<()> {
        let samples = vec![0.5, -0.5, 0.25];
        assert_eq!(prepare_audio(&samples, SAMPLE_RATE)?, samples);
        Ok(())
    }

    #[test]
    fn prepare_audio_resamples_samples_at_other_rates() -> Result<()> {
        let samples = vec![0.5, -0.5, 0.25];
        let resampled = prepare_audio(&samples, 8_000)?;
        assert_ne!(resampled.len(), samples.len());
        assert!(resampled.len() > samples.len());
        Ok(())
    }

    #[test]
    fn pad_audio_to_chunks_keeps_exact_chunk_multiples() {
        assert_eq!(pad_audio_to_chunks(vec![1.0; CHUNK_SIZE]).len(), CHUNK_SIZE);
        assert_eq!(
            pad_audio_to_chunks(vec![1.0; 2 * CHUNK_SIZE]).len(),
            2 * CHUNK_SIZE
        );
    }

    #[test]
    fn pad_audio_to_chunks_pads_partial_chunks_with_zeros() {
        let partial = vec![1.0; CHUNK_SIZE + 1];
        let padded = pad_audio_to_chunks(partial);
        assert_eq!(padded.len(), 2 * CHUNK_SIZE);
        assert!(padded[CHUNK_SIZE + 1..].iter().all(|&value| value == 0.0));

        let partial = vec![1.0; 2 * CHUNK_SIZE + 1];
        assert_eq!(pad_audio_to_chunks(partial).len(), 3 * CHUNK_SIZE);
    }

    #[test]
    fn build_input_tokens_places_prompt_tokens_around_audio_ids() {
        let tokens = build_input_tokens(1, 24);
        assert_eq!(tokens.len(), 3 + TOKENS_PER_CHUNK + 5);
        assert_eq!(
            tokens[..3],
            [TOKEN_BOS, TOKEN_INST_BEGIN, TOKEN_BEGIN_AUDIO]
        );
        assert!(
            tokens[3..3 + TOKENS_PER_CHUNK]
                .iter()
                .all(|&token| token == 24)
        );
        assert_eq!(
            tokens[3 + TOKENS_PER_CHUNK..],
            [
                TOKEN_INST_END,
                TOKEN_LANG,
                TOKEN_COLON,
                TOKEN_EN,
                TOKEN_TRANSCRIBE
            ]
        );

        let tokens = build_input_tokens(2, 24);
        assert_eq!(tokens.len(), 3 + 2 * TOKENS_PER_CHUNK + 5);
        assert_eq!(
            tokens.iter().filter(|&&token| token == 24).count(),
            2 * TOKENS_PER_CHUNK
        );
    }

    #[test]
    fn generated_token_suffix_skips_the_prompt_tokens() {
        assert_eq!(
            generated_token_suffix(&[1, 2, 3, 4, 5], 3).to_vec(),
            vec![4, 5]
        );
        assert_eq!(
            generated_token_suffix(&[1, 2, 3], 3).to_vec(),
            vec![1, 2, 3]
        );
        assert_eq!(generated_token_suffix(&[1, 2], 3).to_vec(), vec![1, 2]);
    }

    #[test]
    fn post_process_trims_and_collapses_whitespace() {
        assert_eq!(
            post_process_transcription("  hello   world  "),
            Some("hello world".to_string())
        );
    }

    #[test]
    fn post_process_strips_mixed_and_single_leading_quotes() {
        assert_eq!(
            post_process_transcription("\"'hello"),
            Some("hello".to_string())
        );
        assert_eq!(
            post_process_transcription("'\"hello"),
            Some("hello".to_string())
        );
        assert_eq!(
            post_process_transcription("'hello"),
            Some("hello".to_string())
        );
    }

    #[test]
    fn post_process_removes_quote_space_artifacts() {
        assert_eq!(
            post_process_transcription("hello \"' world '\" there"),
            Some("hello world there".to_string())
        );
    }

    #[test]
    fn post_process_returns_none_for_empty_or_period_text() {
        assert_eq!(post_process_transcription(""), None);
        assert_eq!(post_process_transcription("   "), None);
        assert_eq!(post_process_transcription("."), None);
    }

    #[test]
    fn post_process_trims_trailing_quotes() {
        assert_eq!(
            post_process_transcription("hello'"),
            Some("hello".to_string())
        );
        assert_eq!(
            post_process_transcription("hello\""),
            Some("hello".to_string())
        );
    }

    #[test]
    fn load_model_config_reads_every_config_field() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("config.json");
        let audio = json!({
            "vocab_size": 7,
            "hidden_size": 9,
            "num_hidden_layers": 2,
            "num_attention_heads": 3,
            "num_key_value_heads": 1,
            "intermediate_size": 11,
            "dropout": 0.1,
            "attention_dropout": 0.2,
            "activation_dropout": 0.3,
            "activation_function": "relu",
            "max_source_positions": 13,
            "layerdrop": 0.4,
            "initializer_range": 0.5,
            "scale_embedding": true,
            "num_mel_bins": 128,
            "head_dim": 64
        });
        let text = json!({
            "vocab_size": 17,
            "hidden_size": 19,
            "intermediate_size": 23,
            "num_hidden_layers": 3,
            "num_attention_heads": 5,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "rms_norm_eps": 1e-6,
            "rope_theta": 12345.0,
            "max_position_embeddings": 29,
            "attention_bias": true
        });
        let config_json = json!({
            "audio_token_id": 99,
            "projector_hidden_act": "relu",
            "audio_config": audio,
            "text_config": text
        });
        std::fs::write(&path, serde_json::to_string(&config_json)?)?;

        let config = load_model_config(&path)?;
        assert_eq!(config.audio_token_id, 99);
        assert_eq!(config.projector_hidden_act, "relu");
        assert_eq!(config.audio_config.hidden_size, 9);
        assert_eq!(config.text_config.hidden_size, 19);
        Ok(())
    }

    #[test]
    fn load_model_config_reports_invalid_json() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("config.json");
        std::fs::write(&path, "{")?;
        let Err(err) = load_model_config(&path) else {
            return Err(anyhow!("expected invalid config error"));
        };
        assert!(err.to_string().contains("Failed to parse config.json"));
        Ok(())
    }

    #[test]
    fn parse_audio_config_reads_every_field() -> Result<()> {
        let audio = json!({
            "vocab_size": 7,
            "hidden_size": 9,
            "num_hidden_layers": 2,
            "num_attention_heads": 3,
            "num_key_value_heads": 1,
            "intermediate_size": 11,
            "dropout": 0.1,
            "attention_dropout": 0.2,
            "activation_dropout": 0.3,
            "activation_function": "relu",
            "max_source_positions": 13,
            "layerdrop": 0.4,
            "initializer_range": 0.5,
            "scale_embedding": true,
            "num_mel_bins": 128,
            "head_dim": 64
        });
        let config = parse_audio_config(&json!({"audio_config": audio}))?;
        assert_eq!(config.vocab_size, 7);
        assert_eq!(config.hidden_size, 9);
        assert_eq!(config.num_hidden_layers, 2);
        assert_eq!(config.num_attention_heads, 3);
        assert_eq!(config.num_key_value_heads, 1);
        assert_eq!(config.intermediate_size, 11);
        assert_eq!(config.dropout, 0.1);
        assert_eq!(config.attention_dropout, 0.2);
        assert_eq!(config.activation_dropout, 0.3);
        assert_eq!(config.activation_function, "relu");
        assert_eq!(config.max_source_positions, 13);
        assert_eq!(config.layerdrop, 0.4);
        assert_eq!(config.initializer_range, 0.5);
        assert!(config.scale_embedding);
        assert_eq!(config.num_mel_bins, 128);
        assert_eq!(config.head_dim, 64);
        Ok(())
    }

    #[test]
    fn parse_audio_config_reports_missing_section() -> Result<()> {
        let Err(err) = parse_audio_config(&json!({})) else {
            return Err(anyhow!("expected missing audio_config error"));
        };
        assert!(err.to_string().contains("Missing audio_config"));
        Ok(())
    }

    #[test]
    fn parse_text_config_reads_every_field() -> Result<()> {
        let text = json!({
            "vocab_size": 17,
            "hidden_size": 19,
            "intermediate_size": 23,
            "num_hidden_layers": 3,
            "num_attention_heads": 5,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "rms_norm_eps": 1e-6,
            "rope_theta": 12345.0,
            "max_position_embeddings": 29,
            "attention_bias": true
        });
        let config = parse_text_config(&json!({"text_config": text}))?;
        assert_eq!(config.vocab_size, 17);
        assert_eq!(config.hidden_size, 19);
        assert_eq!(config.intermediate_size, 23);
        assert_eq!(config.num_hidden_layers, 3);
        assert_eq!(config.num_attention_heads, 5);
        assert_eq!(config.num_key_value_heads, 2);
        assert_eq!(config.head_dim, Some(8));
        assert_eq!(config.rms_norm_eps, 1e-6);
        assert_eq!(config.rope_theta, 12345.0);
        assert_eq!(config.max_position_embeddings, 29);
        assert_eq!(config.use_flash_attn, cfg!(feature = "flash-attn"));
        assert!(config.tie_word_embeddings);
        Ok(())
    }

    #[test]
    fn parse_text_config_reports_missing_section() -> Result<()> {
        let Err(err) = parse_text_config(&json!({})) else {
            return Err(anyhow!("expected missing text_config error"));
        };
        assert!(err.to_string().contains("Missing text_config"));
        Ok(())
    }

    #[test]
    fn parse_text_config_defaults_missing_fields() -> Result<()> {
        let config = parse_text_config(&json!({"text_config": {"attention_bias": false}}))?;
        assert_eq!(config.vocab_size, 131_072);
        assert_eq!(config.head_dim, None);
        assert!(!config.tie_word_embeddings);
        Ok(())
    }

    #[test]
    fn load_model_weights_errors_for_missing_files() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let files = vec![dir.path().join("missing.safetensors")];
        assert!(load_model_weights(&files, &Device::Cpu).is_err());
        Ok(())
    }

    #[test]
    fn transcribe_with_voxtral_rejects_non_3d_features() -> Result<()> {
        let (model, tokenizer, cache, device) = test_voxtral_parts()?;
        let features = Tensor::zeros((1, MEL_BINS), DType::F32, &device)?;
        let Err(err) = transcribe_with_voxtral(&model, &tokenizer, &features, 24, &device, &cache)
        else {
            return Err(anyhow!("expected 3D tensor error"));
        };
        assert!(err.to_string().contains("must be 3D tensor"));
        Ok(())
    }

    #[test]
    fn transcribe_with_voxtral_rejects_wrong_mel_bin_count() -> Result<()> {
        let (model, tokenizer, cache, device) = test_voxtral_parts()?;
        let features = Tensor::zeros((1, 64, 3_000), DType::F32, &device)?;
        let Err(err) = transcribe_with_voxtral(&model, &tokenizer, &features, 24, &device, &cache)
        else {
            return Err(anyhow!("expected mel bin count error"));
        };
        assert!(err.to_string().contains("128 mel bins"));
        Ok(())
    }

    #[test]
    fn transcribe_audio_reports_model_generation_errors() -> Result<()> {
        let (model, tokenizer, cache, device) = test_voxtral_parts()?;
        let voxtral = VoxtralModel {
            model,
            tokenizer,
            device,
            audio_token_id: 24,
            mel_filters: load_mel_filters()?,
            cache,
        };
        assert!(voxtral.transcribe_audio(&[], SAMPLE_RATE).is_err());
        Ok(())
    }
}
