use std::str::FromStr;

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum STTModel {
    #[default]
    WhisperTiny,
    WhisperTinyEn,
    WhisperBase,
    WhisperBaseEn,
    WhisperSmall,
    WhisperSmallEn,
    WhisperMedium,
    WhisperMediumEn,
    WhisperLarge,
    WhisperLargeV2,
    WhisperLargeV3,
    WhisperLargeV3Turbo,
    WhisperDistilMediumEn,
    WhisperDistilLargeV2,
    WhisperDistilLargeV3,
    VoxtralMini,
    VoxtralSmall,
}

impl std::fmt::Display for STTModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

impl STTModel {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WhisperTiny => "whisper-tiny",
            Self::WhisperTinyEn => "whisper-tiny.en",
            Self::WhisperBase => "whisper-base",
            Self::WhisperBaseEn => "whisper-base.en",
            Self::WhisperSmall => "whisper-small",
            Self::WhisperSmallEn => "whisper-small.en",
            Self::WhisperMedium => "whisper-medium",
            Self::WhisperMediumEn => "whisper-medium.en",
            Self::WhisperLarge => "whisper-large",
            Self::WhisperLargeV2 => "whisper-large-v2",
            Self::WhisperLargeV3 => "whisper-large-v3",
            Self::WhisperLargeV3Turbo => "whisper-large-v3-turbo",
            Self::WhisperDistilMediumEn => "whisper-distil-medium.en",
            Self::WhisperDistilLargeV2 => "whisper-distil-large-v2",
            Self::WhisperDistilLargeV3 => "whisper-distil-large-v3",
            Self::VoxtralMini => "voxtral-mini",
            Self::VoxtralSmall => "voxtral-small",
        }
    }

    pub const fn is_voxtral(self) -> bool {
        matches!(self, Self::VoxtralMini | Self::VoxtralSmall)
    }

    pub const fn model_and_revision(self) -> (&'static str, &'static str) {
        match self {
            Self::WhisperTiny => ("openai/whisper-tiny", "main"),
            Self::WhisperTinyEn => ("openai/whisper-tiny.en", "main"),
            Self::WhisperBase => ("openai/whisper-base", "main"),
            Self::WhisperBaseEn => ("openai/whisper-base.en", "main"),
            Self::WhisperSmall => ("openai/whisper-small", "main"),
            Self::WhisperSmallEn => ("openai/whisper-small.en", "main"),
            Self::WhisperMedium => ("openai/whisper-medium", "main"),
            Self::WhisperMediumEn => ("openai/whisper-medium.en", "main"),
            Self::WhisperLarge => ("openai/whisper-large", "main"),
            Self::WhisperLargeV2 => ("openai/whisper-large-v2", "main"),
            Self::WhisperLargeV3 => ("openai/whisper-large-v3", "main"),
            Self::WhisperLargeV3Turbo => ("openai/whisper-large-v3-turbo", "main"),
            Self::WhisperDistilMediumEn => ("distil-whisper/distil-medium.en", "main"),
            Self::WhisperDistilLargeV2 => ("distil-whisper/distil-large-v2", "main"),
            Self::WhisperDistilLargeV3 => ("distil-whisper/distil-large-v3", "main"),
            Self::VoxtralMini => ("mistralai/Voxtral-Mini-3B-2507", "main"),
            Self::VoxtralSmall => ("mistralai/Voxtral-Small-24B-2507", "main"),
        }
    }
}

impl FromStr for STTModel {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        // Support OpenAI model aliases
        match s {
            "whisper-1" | "whisper-tiny" => Ok(Self::WhisperTiny),
            "whisper-tiny.en" => Ok(Self::WhisperTinyEn),
            "whisper-base" => Ok(Self::WhisperBase),
            "whisper-base.en" => Ok(Self::WhisperBaseEn),
            "whisper-small" => Ok(Self::WhisperSmall),
            "whisper-small.en" => Ok(Self::WhisperSmallEn),
            "whisper-medium" => Ok(Self::WhisperMedium),
            "whisper-medium.en" => Ok(Self::WhisperMediumEn),
            "whisper-large" => Ok(Self::WhisperLarge),
            "whisper-large-v2" => Ok(Self::WhisperLargeV2),
            "whisper-large-v3" => Ok(Self::WhisperLargeV3),
            "whisper-large-v3-turbo" => Ok(Self::WhisperLargeV3Turbo),
            "whisper-distil-medium.en" => Ok(Self::WhisperDistilMediumEn),
            "whisper-distil-large-v2" => Ok(Self::WhisperDistilLargeV2),
            "whisper-distil-large-v3" => Ok(Self::WhisperDistilLargeV3),
            "voxtral-mini" => Ok(Self::VoxtralMini),
            "voxtral-small" => Ok(Self::VoxtralSmall),
            _ => Err(format!("Unknown model: {s}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::{Result, anyhow};

    const ALL_MODELS: [STTModel; 17] = [
        STTModel::WhisperTiny,
        STTModel::WhisperTinyEn,
        STTModel::WhisperBase,
        STTModel::WhisperBaseEn,
        STTModel::WhisperSmall,
        STTModel::WhisperSmallEn,
        STTModel::WhisperMedium,
        STTModel::WhisperMediumEn,
        STTModel::WhisperLarge,
        STTModel::WhisperLargeV2,
        STTModel::WhisperLargeV3,
        STTModel::WhisperLargeV3Turbo,
        STTModel::WhisperDistilMediumEn,
        STTModel::WhisperDistilLargeV2,
        STTModel::WhisperDistilLargeV3,
        STTModel::VoxtralMini,
        STTModel::VoxtralSmall,
    ];

    const MODEL_NAMES: [(STTModel, &str); 17] = [
        (STTModel::WhisperTiny, "whisper-tiny"),
        (STTModel::WhisperTinyEn, "whisper-tiny.en"),
        (STTModel::WhisperBase, "whisper-base"),
        (STTModel::WhisperBaseEn, "whisper-base.en"),
        (STTModel::WhisperSmall, "whisper-small"),
        (STTModel::WhisperSmallEn, "whisper-small.en"),
        (STTModel::WhisperMedium, "whisper-medium"),
        (STTModel::WhisperMediumEn, "whisper-medium.en"),
        (STTModel::WhisperLarge, "whisper-large"),
        (STTModel::WhisperLargeV2, "whisper-large-v2"),
        (STTModel::WhisperLargeV3, "whisper-large-v3"),
        (STTModel::WhisperLargeV3Turbo, "whisper-large-v3-turbo"),
        (STTModel::WhisperDistilMediumEn, "whisper-distil-medium.en"),
        (STTModel::WhisperDistilLargeV2, "whisper-distil-large-v2"),
        (STTModel::WhisperDistilLargeV3, "whisper-distil-large-v3"),
        (STTModel::VoxtralMini, "voxtral-mini"),
        (STTModel::VoxtralSmall, "voxtral-small"),
    ];

    const MODEL_REPOS: [(STTModel, &str); 17] = [
        (STTModel::WhisperTiny, "openai/whisper-tiny"),
        (STTModel::WhisperTinyEn, "openai/whisper-tiny.en"),
        (STTModel::WhisperBase, "openai/whisper-base"),
        (STTModel::WhisperBaseEn, "openai/whisper-base.en"),
        (STTModel::WhisperSmall, "openai/whisper-small"),
        (STTModel::WhisperSmallEn, "openai/whisper-small.en"),
        (STTModel::WhisperMedium, "openai/whisper-medium"),
        (STTModel::WhisperMediumEn, "openai/whisper-medium.en"),
        (STTModel::WhisperLarge, "openai/whisper-large"),
        (STTModel::WhisperLargeV2, "openai/whisper-large-v2"),
        (STTModel::WhisperLargeV3, "openai/whisper-large-v3"),
        (
            STTModel::WhisperLargeV3Turbo,
            "openai/whisper-large-v3-turbo",
        ),
        (
            STTModel::WhisperDistilMediumEn,
            "distil-whisper/distil-medium.en",
        ),
        (
            STTModel::WhisperDistilLargeV2,
            "distil-whisper/distil-large-v2",
        ),
        (
            STTModel::WhisperDistilLargeV3,
            "distil-whisper/distil-large-v3",
        ),
        (STTModel::VoxtralMini, "mistralai/Voxtral-Mini-3B-2507"),
        (STTModel::VoxtralSmall, "mistralai/Voxtral-Small-24B-2507"),
    ];

    #[test]
    fn parses_every_supported_name_and_alias() -> Result<()> {
        let cases: [(&str, STTModel); 18] = [
            ("whisper-1", STTModel::WhisperTiny),
            ("whisper-tiny", STTModel::WhisperTiny),
            ("whisper-tiny.en", STTModel::WhisperTinyEn),
            ("whisper-base", STTModel::WhisperBase),
            ("whisper-base.en", STTModel::WhisperBaseEn),
            ("whisper-small", STTModel::WhisperSmall),
            ("whisper-small.en", STTModel::WhisperSmallEn),
            ("whisper-medium", STTModel::WhisperMedium),
            ("whisper-medium.en", STTModel::WhisperMediumEn),
            ("whisper-large", STTModel::WhisperLarge),
            ("whisper-large-v2", STTModel::WhisperLargeV2),
            ("whisper-large-v3", STTModel::WhisperLargeV3),
            ("whisper-large-v3-turbo", STTModel::WhisperLargeV3Turbo),
            ("whisper-distil-medium.en", STTModel::WhisperDistilMediumEn),
            ("whisper-distil-large-v2", STTModel::WhisperDistilLargeV2),
            ("whisper-distil-large-v3", STTModel::WhisperDistilLargeV3),
            ("voxtral-mini", STTModel::VoxtralMini),
            ("voxtral-small", STTModel::VoxtralSmall),
        ];
        for (input, expected) in cases {
            let parsed = input
                .parse::<STTModel>()
                .map_err(|e| anyhow!("failed to parse {input}: {e}"))?;
            assert_eq!(parsed, expected, "input {input}");
        }
        Ok(())
    }

    #[test]
    fn rejects_unknown_model() -> Result<()> {
        for input in [
            "whisper-ultra",
            "",
            "Whisper-Base",
            "voxtral-medium",
            "whisper-1 ",
        ] {
            let Err(err) = input.parse::<STTModel>() else {
                return Err(anyhow!("expected unknown model error for {input}"));
            };
            assert_eq!(err, format!("Unknown model: {input}"));
        }
        Ok(())
    }

    #[test]
    fn display_matches_as_str() {
        for model in ALL_MODELS {
            assert_eq!(model.to_string(), model.as_str(), "model {model:?}");
        }
    }

    #[test]
    fn as_str_matches_expected_names() {
        for (model, name) in MODEL_NAMES {
            assert_eq!(model.as_str(), name, "model {model:?}");
        }
    }

    #[test]
    fn round_trips_every_model() -> Result<()> {
        for (model, name) in MODEL_NAMES {
            let parsed = name
                .parse::<STTModel>()
                .map_err(|e| anyhow!("failed to parse {name}: {e}"))?;
            assert_eq!(parsed, model, "name {name}");
        }
        Ok(())
    }

    #[test]
    fn model_and_revision_matches_expected() {
        for (model, repo) in MODEL_REPOS {
            assert_eq!(
                model.model_and_revision(),
                (repo, "main"),
                "model {model:?}"
            );
        }
    }

    #[test]
    fn voxtral_detection() {
        let voxtral = [STTModel::VoxtralMini, STTModel::VoxtralSmall];
        for model in ALL_MODELS {
            assert_eq!(
                model.is_voxtral(),
                voxtral.contains(&model),
                "model {model:?}"
            );
        }
    }
}
