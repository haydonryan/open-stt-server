use anyhow::Result;
use symphonia::core::audio::GenericAudioBufferRef;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::{MediaSourceStream, MediaSourceStreamOptions};
use symphonia::core::meta::MetadataOptions;

fn append_mono_samples(samples: &mut Vec<f32>, data: &GenericAudioBufferRef<'_>) {
    // Downmix to mono (channel 0 only)
    let mut channels = Vec::<Vec<f32>>::new();
    data.copy_to_vecs_planar(&mut channels);

    let Some(converted) = channels.into_iter().next() else {
        return;
    };

    let max_abs = converted.iter().map(|&x| x.abs()).fold(0.0f32, f32::max);
    if max_abs > 0.0 && max_abs < 1e-3 {
        let scale = 0.5 / max_abs;
        samples.extend(converted.iter().map(|&x| x * scale));
    } else {
        samples.extend(converted);
    }
}

/// Decode audio bytes (any format supported by symphonia) to mono PCM f32 samples.
pub fn decode_audio_bytes(data: &[u8]) -> Result<(Vec<f32>, u32)> {
    let cursor = std::io::Cursor::new(data);
    let mss = MediaSourceStream::new(Box::new(cursor), MediaSourceStreamOptions::default());

    let hint = Hint::new();
    let mut format = symphonia::default::get_probe().probe(
        &hint,
        mss,
        FormatOptions::default(),
        MetadataOptions::default(),
    )?;

    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| anyhow::anyhow!("No supported audio tracks found"))?;

    let audio_params = track
        .codec_params
        .as_ref()
        .and_then(|params| params.audio())
        .ok_or_else(|| anyhow::anyhow!("Audio track missing codec parameters"))?;

    let dec_opts = AudioDecoderOptions::default();
    let mut decoder =
        symphonia::default::get_codecs().make_audio_decoder(audio_params, &dec_opts)?;

    let track_id = track.id;
    let sample_rate = audio_params.sample_rate.unwrap_or(16000);
    let mut pcm_data = Vec::new();

    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            Err(Error::IoError(e)) => {
                if e.kind() == std::io::ErrorKind::UnexpectedEof {
                    break;
                }
                return Err(e.into());
            }
            Err(e) => return Err(e.into()),
        };

        if packet.track_id != track_id {
            continue;
        }

        let decoded_audio = decoder.decode(&packet)?;
        append_mono_samples(&mut pcm_data, &decoded_audio);
    }

    if pcm_data.is_empty() {
        return Err(anyhow::anyhow!("Audio file contained no PCM samples"));
    }

    Ok((pcm_data, sample_rate))
}

#[cfg(test)]
mod tests {
    use super::*;
    use symphonia::core::audio::{AudioBuffer, AudioMut, AudioSpec, Channels};

    /// Build a planar audio buffer with the supplied channels for append tests.
    fn audio_buffer(channels: &[Vec<f32>]) -> AudioBuffer<f32> {
        if channels.is_empty() {
            return AudioBuffer::<f32>::default();
        }
        let frames = channels.first().map_or(0, Vec::len);
        let channel_count = u16::try_from(channels.len()).expect("channel count fits u16");
        let spec = AudioSpec::new(8000, Channels::Discrete(channel_count));
        let mut buffer = AudioBuffer::<f32>::new(spec, frames);
        buffer.resize_with_sample(frames, 0.0);
        buffer.copy_from_slice_planar(channels);
        buffer
    }

    // WAV header fields are fixed-width; the truncating casts are inherent to the format.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "WAV header fields are fixed-width; the casts are inherent to the format"
    )]
    fn wav_header(
        sample_rate: u32,
        channels: u16,
        bits_per_sample: u16,
        data_size: u32,
    ) -> Vec<u8> {
        let block_align = u32::from(channels) * u32::from(bits_per_sample) / 8;
        let byte_rate = sample_rate * block_align;

        let mut wav = Vec::with_capacity(44 + data_size as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_size).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&channels.to_le_bytes());
        wav.extend_from_slice(&sample_rate.to_le_bytes());
        wav.extend_from_slice(&byte_rate.to_le_bytes());
        wav.extend_from_slice(&(block_align as u16).to_le_bytes());
        wav.extend_from_slice(&bits_per_sample.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_size.to_le_bytes());
        wav
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::needless_range_loop,
        reason = "WAV samples are interleaved frame-major and header lengths are fixed-width"
    )]
    fn build_pcm_wav(
        sample_rate: u32,
        channels: u16,
        bits_per_sample: u16,
        samples: &[Vec<i32>],
    ) -> Vec<u8> {
        let frames = samples.first().map_or(0, Vec::len);
        let block_align = u32::from(channels) * u32::from(bits_per_sample) / 8;
        let data_size = (frames as u32) * block_align;
        let mut wav = wav_header(sample_rate, channels, bits_per_sample, data_size);

        for frame in 0..frames {
            for channel in 0..usize::from(channels) {
                let sample = samples[channel][frame];
                match bits_per_sample {
                    8 => wav.push(u8::try_from(sample + 128).expect("8-bit PCM sample fits u8")),
                    16 => wav.extend_from_slice(
                        &i16::try_from(sample)
                            .expect("16-bit PCM sample fits i16")
                            .to_le_bytes(),
                    ),
                    24 => wav.extend_from_slice(&sample.to_le_bytes()[..3]),
                    32 => wav.extend_from_slice(&sample.to_le_bytes()),
                    _ => (),
                }
            }
        }

        wav
    }

    /// Build a mono 16-bit PCM WAV whose header declares more frames than the data holds.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "WAV data lengths are fixed-width in the header; the casts are inherent to the format"
    )]
    fn build_truncated_wav(
        sample_rate: u32,
        declared_frames: usize,
        actual_frames: usize,
    ) -> Vec<u8> {
        let block_align = 2u32;
        let declared_size = (declared_frames as u32) * block_align;
        let mut wav = wav_header(sample_rate, 1, 16, declared_size);
        let mut phase: i16 = 0;
        for _ in 0..actual_frames {
            phase = phase.wrapping_add(997);
            wav.extend_from_slice(&phase.to_le_bytes());
        }
        wav
    }

    fn assert_samples_exact(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len(), "sample count mismatch");
        for (actual, expected) in actual.iter().zip(expected) {
            assert!(
                actual.to_bits() == expected.to_bits(),
                "expected {expected}, got {actual}"
            );
        }
    }

    fn build_wav(sample_rate: u32, sample_count: usize) -> Vec<u8> {
        let mut phase: i16 = 0;
        let mut samples = Vec::with_capacity(sample_count);
        for _ in 0..sample_count {
            phase = phase.wrapping_add(997);
            samples.push(i32::from(phase));
        }
        build_pcm_wav(sample_rate, 1, 16, &[samples])
    }

    #[test]
    fn append_mono_samples_appends_mono_channel_to_existing_samples() {
        let buffer = audio_buffer(&[vec![0.25, -0.5, 0.75]]);
        let mut samples = vec![1.5];

        append_mono_samples(&mut samples, &GenericAudioBufferRef::F32(&buffer));

        assert_samples_exact(&samples, &[1.5, 0.25, -0.5, 0.75]);
    }

    #[test]
    fn append_mono_samples_appends_only_the_first_channel_of_stereo_audio() {
        let buffer = audio_buffer(&[vec![0.1, 0.2, 0.3], vec![0.9, 0.8, 0.7]]);
        let mut samples = Vec::new();

        append_mono_samples(&mut samples, &GenericAudioBufferRef::F32(&buffer));

        assert_samples_exact(&samples, &[0.1, 0.2, 0.3]);
    }

    #[test]
    fn append_mono_samples_scales_quiet_signals_to_half_full_scale() {
        let buffer = audio_buffer(&[vec![0.0001, -0.0002, 0.0004]]);
        let mut samples = Vec::new();

        append_mono_samples(&mut samples, &GenericAudioBufferRef::F32(&buffer));

        let expected = [0.125, -0.25, 0.5];
        assert_eq!(samples.len(), expected.len());
        for (actual, expected) in samples.iter().zip(expected) {
            assert!(
                (actual - expected).abs() < 1e-5,
                "expected {expected}, got {actual}"
            );
        }
    }

    #[test]
    fn append_mono_samples_leaves_silence_unscaled() {
        let buffer = audio_buffer(&[vec![0.0, 0.0]]);
        let mut samples = Vec::new();

        append_mono_samples(&mut samples, &GenericAudioBufferRef::F32(&buffer));

        assert_samples_exact(&samples, &[0.0, 0.0]);
    }

    #[test]
    fn append_mono_samples_does_not_scale_at_the_quiet_threshold() {
        let buffer = audio_buffer(&[vec![0.001, -0.001]]);
        let mut samples = Vec::new();

        append_mono_samples(&mut samples, &GenericAudioBufferRef::F32(&buffer));

        assert_samples_exact(&samples, &[0.001, -0.001]);
    }

    #[test]
    fn append_mono_samples_leaves_samples_unchanged_when_buffer_has_no_channels() {
        let buffer = audio_buffer(&[]);
        let mut samples = vec![0.5];

        append_mono_samples(&mut samples, &GenericAudioBufferRef::F32(&buffer));

        assert_samples_exact(&samples, &[0.5]);
    }

    #[test]
    fn decodes_generated_wav_with_expected_sample_count_and_rate() {
        let sample_rate = 8000;
        let sample_count = 8000; // 1 second of audio
        let wav = build_wav(sample_rate, sample_count);

        let (pcm, decoded_rate) =
            decode_audio_bytes(&wav).expect("generated WAV should decode successfully");

        assert_eq!(
            decoded_rate, sample_rate,
            "sample rate should match the WAV header"
        );
        assert_eq!(
            pcm.len(),
            sample_count,
            "sample count should match the generated audio"
        );
        assert!(
            pcm.iter().any(|&s| s != 0.0),
            "decoded audio should contain non-zero samples"
        );
    }

    #[test]
    fn decodes_stereo_wav_using_the_first_channel() {
        let left = vec![1000, -2000, 3000, -4000];
        let right = vec![2000, -3000, 4000, -5000];
        let wav = build_pcm_wav(16000, 2, 16, &[left.clone(), right]);

        let (pcm, decoded_rate) =
            decode_audio_bytes(&wav).expect("stereo WAV should decode successfully");

        assert_eq!(decoded_rate, 16000);
        assert_eq!(pcm.len(), left.len());
        for (decoded, source) in pcm.iter().zip(&left) {
            let expected =
                f32::from(i16::try_from(*source).expect("left sample fits i16")) / 32_768.0;
            assert!(
                (decoded - expected).abs() < 1e-6,
                "expected {expected}, got {decoded}"
            );
        }
    }

    #[test]
    fn decodes_eight_bit_wav_variant() {
        let wav = build_pcm_wav(16000, 1, 8, &[vec![0, 127, -128]]);

        let (pcm, decoded_rate) =
            decode_audio_bytes(&wav).expect("8-bit WAV should decode successfully");

        assert_eq!(decoded_rate, 16000);
        assert_eq!(pcm.len(), 3);
        assert!((pcm[0] - 0.0).abs() < 1e-6);
        assert!((pcm[1] - 127.0 / 128.0).abs() < 1e-6);
        assert!((pcm[2] + 1.0).abs() < 1e-6);
    }

    #[test]
    fn decodes_twenty_four_bit_wav_variant() {
        let wav = build_pcm_wav(16000, 1, 24, &[vec![4_194_304, -4_194_304, 2_097_152]]);

        let (pcm, decoded_rate) =
            decode_audio_bytes(&wav).expect("24-bit WAV should decode successfully");

        assert_eq!(decoded_rate, 16000);
        assert_eq!(pcm.len(), 3);
        let expected = [0.5, -0.5, 0.25];
        for (actual, expected) in pcm.iter().zip(expected) {
            assert!(
                (actual - expected).abs() < 1e-6,
                "expected {expected}, got {actual}"
            );
        }
    }

    #[test]
    fn decode_audio_bytes_rejects_empty_input() {
        assert!(
            decode_audio_bytes(&[]).is_err(),
            "empty input should not decode"
        );
    }

    #[test]
    fn decode_audio_bytes_rejects_truncated_wav_header() {
        assert!(
            decode_audio_bytes(b"RIFF").is_err(),
            "truncated WAV header should not decode"
        );
    }

    #[test]
    fn decode_audio_bytes_rejects_random_bytes() {
        assert!(
            decode_audio_bytes(&[0u8; 64]).is_err(),
            "random bytes should not decode"
        );
    }

    #[test]
    fn decode_audio_bytes_rejects_wav_without_samples() {
        let wav = build_pcm_wav(8000, 1, 16, &[Vec::new()]);
        let err = decode_audio_bytes(&wav).expect_err("empty WAV should not decode");
        assert!(
            err.to_string().contains("no PCM samples"),
            "expected the no-PCM-samples error, got {err}"
        );
    }

    #[test]
    fn decode_audio_bytes_keeps_complete_packets_when_wav_data_is_truncated() {
        let wav = build_truncated_wav(16000, 2000, 1152);

        let (pcm, decoded_rate) = decode_audio_bytes(&wav)
            .expect("truncated WAV should return the complete packets decoded before EOF");

        assert_eq!(decoded_rate, 16000);
        assert_eq!(pcm.len(), 1152);
    }
}
