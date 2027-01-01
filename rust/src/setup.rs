//! The first start: which models suit this computer.

use crate::config::Config;
use crate::models;

/// Models for the live transcript (and files), and for the transcription after a recording.
#[derive(Debug, PartialEq)]
pub struct Profile {
    pub name: &'static str,
    /// For the command line; the window has its own, translated
    pub about: &'static str,
    model: &'static str,
    /// Empty: the same
    refine_model: &'static str,
}

pub const PROFILES: [Profile; 3] = [
    Profile { name: "fast", about: "base, then small for the final transcript: for computers with few cores", model: "base", refine_model: "small" },
    Profile { name: "balanced", about: "small: live text about 2 s after it was said", model: "small", refine_model: "" },
    Profile { name: "accurate", about: "small, then large-v3-turbo for the final transcript: slow without a graphics card", model: "small", refine_model: "large-v3-turbo" },
];

impl Profile {
    pub fn find(name: &str) -> Option<&'static Self> {
        PROFILES.iter().find(|p| p.name == name)
    }

    /// The one that a configuration has.
    pub fn of(config: &Config) -> Option<&'static Self> {
        PROFILES.iter().find(|p| p.model == config.asr.model && p.refine_model == config.live.refine_model)
    }

    pub fn apply(&self, config: &mut Config) {
        config.asr.model = self.model.into();
        config.live.refine_model = self.refine_model.into();
    }

    /// How large all models are that it needs.
    pub fn size(&self, config: &Config) -> String {
        let mut config = config.clone();
        self.apply(&mut config);
        models::total_size(&models::needed(&config, true)).unwrap_or_default()
    }
}

pub fn cores() -> usize {
    std::thread::available_parallelism().map_or(1, usize::from)
}

/// `small` needs some processor to keep up with what is said, `large-v3-turbo` a graphics card.
pub fn recommended() -> &'static Profile {
    recommend(cores(), cfg!(any(feature = "vulkan", feature = "metal", feature = "cuda")))
}

fn recommend(cores: usize, gpu: bool) -> &'static Profile {
    match cores {
        _ if gpu => &PROFILES[2],
        8.. => &PROFILES[1],
        _ => &PROFILES[0],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_profile_for_the_computer() {
        assert_eq!((recommend(4, false).name, recommend(16, false).name, recommend(4, true).name), ("fast", "balanced", "accurate"));
    }

    #[test]
    fn profiles_are_recognised_in_settings() {
        let mut config = Config::default();
        assert_eq!(Profile::of(&config).unwrap().name, "balanced");
        for p in &PROFILES {
            p.apply(&mut config);
            assert_eq!(Profile::of(&config), Some(p));
            assert!(p.size(&config).contains('B'), "{}", p.name);
        }
        config.asr.model = "tiny".into();
        assert!(Profile::of(&config).is_none() && Profile::find("x").is_none());
    }
}
