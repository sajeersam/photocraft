//! Built-in **Web Bridge** plug-in for zero-API-cost Generative Fill & Expand using an existing
//! **ChatGPT Go / Web** (`chatgpt.com`) or **Gemini Pro / Web** (`gemini.google.com`) browser
//! subscription.
//!
//! Workflow:
//! 1. PhotoCraft exports the context/expanded canvas with the masked region highlighted in solid
//!    bright magenta (`#FF00FF`) plus a tailored prompt and opens the user's chosen web AI in
//!    their default browser.
//! 2. The user pastes (`Ctrl+V`) or drags the image into ChatGPT Go / Gemini Pro, generates 1–4
//!    results, and copies (or downloads) the output.
//! 3. PhotoCraft imports the result from the OS clipboard or file picker, aligns it to the exact
//!    target rect, applies the feathered selection/expand mask so unmasked pixels remain untouched,
//!    and lands it as a non-destructive Generative Layer.

use std::path::PathBuf;
use std::sync::{OnceLock, RwLock};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Official ChatGPT web URL (works with ChatGPT Free, Go, Plus, Pro).
pub const CHATGPT_WEB_URL: &str = "https://chatgpt.com/";

/// Official Gemini web URL (works with Gemini Free, Google AI Plus, Pro, Ultra).
pub const GEMINI_WEB_URL: &str = "https://gemini.google.com/app";

/// Supported Web Bridge target destinations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WebBridgeTarget {
    #[default]
    ChatGpt,
    Gemini,
    Custom,
}

impl WebBridgeTarget {
    /// Parses a target identifier (`"chatgpt"`, `"gemini"`, `"custom"`).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "chatgpt" | "chatgpt_go" | "openai" => Some(Self::ChatGpt),
            "gemini" | "gemini_pro" | "google" => Some(Self::Gemini),
            "custom" => Some(Self::Custom),
            _ => None,
        }
    }

    /// Stable machine identifier.
    pub fn id(self) -> &'static str {
        match self {
            Self::ChatGpt => "chatgpt",
            Self::Gemini => "gemini",
            Self::Custom => "custom",
        }
    }

    /// Human-readable label shown in the UI.
    pub fn label(self) -> &'static str {
        match self {
            Self::ChatGpt => "ChatGPT Go / Web",
            Self::Gemini => "Gemini Pro / Web",
            Self::Custom => "Custom Web AI",
        }
    }

    /// Resolves the browser URL for this target.
    pub fn url(self, custom_url: &str) -> &str {
        match self {
            Self::ChatGpt => CHATGPT_WEB_URL,
            Self::Gemini => GEMINI_WEB_URL,
            Self::Custom => {
                let trimmed = custom_url.trim();
                if trimmed.is_empty() { CHATGPT_WEB_URL } else { trimmed }
            }
        }
    }
}

/// Persistent preferences for the built-in Web Bridge plug-in.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WebBridgeConfig {
    /// Preferred web AI destination.
    #[serde(default)]
    pub target: WebBridgeTarget,
    /// Optional custom URL when `target == Custom`.
    #[serde(default)]
    pub custom_url: String,
    /// Automatically open the browser URL when starting a Web Bridge job.
    #[serde(default = "default_true")]
    pub auto_open_browser: bool,
    /// Automatically copy the magenta-guided image to the OS clipboard on start.
    #[serde(default = "default_true")]
    pub auto_copy_image: bool,
}

fn default_true() -> bool {
    true
}

impl Default for WebBridgeConfig {
    fn default() -> Self {
        Self {
            target: WebBridgeTarget::ChatGpt,
            custom_url: String::new(),
            auto_open_browser: true,
            auto_copy_image: true,
        }
    }
}

impl WebBridgeConfig {
    /// Normalizes fields.
    pub fn sanitized(mut self) -> Self {
        self.custom_url = self.custom_url.trim().to_string();
        self
    }

    /// Effective browser URL for the active target.
    pub fn active_url(&self) -> &str {
        self.target.url(&self.custom_url)
    }

    /// Public JSON representation returned by `plugin.webbridge.settings`.
    pub fn public_json(&self) -> Value {
        json!({
            "target": self.target.id(),
            "targetLabel": self.target.label(),
            "url": self.active_url(),
            "customUrl": self.custom_url,
            "autoOpenBrowser": self.auto_open_browser,
            "autoCopyImage": self.auto_copy_image,
        })
    }
}

/// Files exported for a single Web Bridge session.
#[derive(Clone, Debug)]
pub struct WebBridgeExport {
    pub folder: PathBuf,
    pub guide_path: PathBuf,
    pub original_path: PathBuf,
    pub mask_path: PathBuf,
    pub prompt_path: PathBuf,
}

static STORE: OnceLock<RwLock<WebBridgeConfig>> = OnceLock::new();

fn store() -> &'static RwLock<WebBridgeConfig> {
    STORE.get_or_init(|| RwLock::new(load_from_disk().unwrap_or_default().sanitized()))
}

/// Returns the current Web Bridge configuration.
pub fn config() -> WebBridgeConfig {
    store().read().map(|g| g.clone()).unwrap_or_default()
}

/// Updates the Web Bridge configuration in memory and optionally persists it on disk.
pub fn set_config(next: WebBridgeConfig, persist: bool) -> Result<WebBridgeConfig, String> {
    let clean = next.sanitized();
    if let Ok(mut guard) = store().write() {
        *guard = clean.clone();
    }
    if persist {
        save_to_disk(&clean)?;
    }
    Ok(clean)
}

#[cfg(not(target_arch = "wasm32"))]
fn config_file_path() -> Option<PathBuf> {
    dirs::config_dir().map(|dir| dir.join("photocraft").join("web_bridge_plugin.json"))
}

#[cfg(not(target_arch = "wasm32"))]
fn load_from_disk() -> Option<WebBridgeConfig> {
    let path = config_file_path()?;
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

#[cfg(target_arch = "wasm32")]
fn load_from_disk() -> Option<WebBridgeConfig> {
    None
}

#[cfg(not(target_arch = "wasm32"))]
fn save_to_disk(cfg: &WebBridgeConfig) -> Result<(), String> {
    let Some(path) = config_file_path() else {
        return Err("Could not locate OS config directory for Web Bridge settings.".into());
    };
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("Failed to create config directory: {e}"))?;
    }
    let body = serde_json::to_string_pretty(cfg).map_err(|e| format!("Failed to serialize Web Bridge config: {e}"))?;
    std::fs::write(&path, body).map_err(|e| format!("Failed to write Web Bridge config: {e}"))?;
    Ok(())
}

#[cfg(target_arch = "wasm32")]
fn save_to_disk(_cfg: &WebBridgeConfig) -> Result<(), String> {
    Ok(())
}

/// Builds an RGBA8 guide image where the edit/expand region (`mask_rgba` alpha == 0) is painted
/// bright solid magenta (`#FF00FF`) so browser chat models (ChatGPT Go / Gemini Pro) see the
/// exact area to replace or outpaint from a single uploaded image.
pub fn build_guide_image(width: u32, height: u32, image_rgba: &[u8], mask_rgba: &[u8]) -> Vec<u8> {
    let count = (width as usize).saturating_mul(height as usize);
    let mut out = Vec::with_capacity(count.saturating_mul(4));
    for idx in 0..count {
        let base = idx * 4;
        let keep = mask_rgba.get(base + 3).copied().unwrap_or(255);
        if keep < 128 {
            out.extend_from_slice(&[255, 0, 255, 255]);
        } else {
            let r = image_rgba.get(base).copied().unwrap_or(0);
            let g = image_rgba.get(base + 1).copied().unwrap_or(0);
            let b = image_rgba.get(base + 2).copied().unwrap_or(0);
            let a = image_rgba.get(base + 3).copied().unwrap_or(255);
            out.extend_from_slice(&[r, g, b, a]);
        }
    }
    out
}

/// Formats a clear copy-paste instruction tailored for ChatGPT Go or Gemini Pro web image editing.
pub fn build_web_prompt(user_prompt: &str, is_expand: bool) -> String {
    let trimmed = user_prompt.trim();
    match (is_expand, trimmed.is_empty()) {
        (false, false) => format!(
            "Edit this image by replacing ONLY the bright magenta (#FF00FF) area with: {trimmed}. \
             Keep every pixel outside the magenta area completely unchanged, preserve the exact framing and aspect ratio, and blend the edges seamlessly."
        ),
        (false, true) => "Edit this image by seamlessly filling and removing the bright magenta (#FF00FF) area so it naturally matches the surrounding background, lighting, and textures. Keep everything outside the magenta area completely unchanged and preserve the exact aspect ratio.".to_string(),
        (true, false) => format!(
            "Outpaint and extend this image into the bright magenta (#FF00FF) border regions: {trimmed}. \
             Keep the original center image completely unchanged in position and detail, preserve the exact aspect ratio, and blend the expanded borders naturally."
        ),
        (true, true) => "Outpaint and seamlessly extend this image naturally into the bright magenta (#FF00FF) border regions, matching lighting, perspective, textures, and style. Keep the original center image completely unchanged in position and detail, and preserve the exact aspect ratio.".to_string(),
    }
}

/// Writes the prepared guide image, clean original, mask, and prompt text into a session folder
/// under the OS temporary directory so the user can drag-and-drop or copy into their browser.
#[cfg(not(target_arch = "wasm32"))]
pub fn export_session_files(guide_png: &[u8], original_png: &[u8], mask_bw_png: &[u8], prompt_text: &str) -> Result<WebBridgeExport, String> {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    let folder = crate::system_temp_dir().join("photocraft_web_bridge").join(format!("job_{stamp}"));
    std::fs::create_dir_all(&folder).map_err(|e| format!("Failed to create Web Bridge export folder: {e}"))?;

    let guide_path = folder.join("1_upload_this_image.png");
    let original_path = folder.join("2_original.png");
    let mask_path = folder.join("3_mask.png");
    let prompt_path = folder.join("prompt.txt");

    std::fs::write(&guide_path, guide_png).map_err(|e| format!("Failed to write guide image: {e}"))?;
    std::fs::write(&original_path, original_png).map_err(|e| format!("Failed to write original image: {e}"))?;
    std::fs::write(&mask_path, mask_bw_png).map_err(|e| format!("Failed to write mask image: {e}"))?;
    std::fs::write(&prompt_path, prompt_text).map_err(|e| format!("Failed to write prompt file: {e}"))?;

    Ok(WebBridgeExport { folder, guide_path, original_path, mask_path, prompt_path })
}

#[cfg(target_arch = "wasm32")]
pub fn export_session_files(_guide_png: &[u8], _original_png: &[u8], _mask_bw_png: &[u8], _prompt_text: &str) -> Result<WebBridgeExport, String> {
    Err("Web Bridge file export requires the native desktop build of PhotoCraft.".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guide_image_marks_edit_pixels_magenta() {
        // 2x1 image: pixel 0 kept (mask alpha=255), pixel 1 edited (mask alpha=0)
        let img = [10, 20, 30, 255, 40, 50, 60, 255];
        let mask = [0, 0, 0, 255, 0, 0, 0, 0];
        let guide = build_guide_image(2, 1, &img, &mask);
        assert_eq!(&guide[0..4], &[10, 20, 30, 255]);
        assert_eq!(&guide[4..8], &[255, 0, 255, 255]);
    }

    #[test]
    fn prompts_and_targets_format_cleanly() {
        let p_fill = build_web_prompt("red hat", false);
        assert!(p_fill.contains("red hat"));
        assert!(p_fill.contains("#FF00FF"));

        let p_exp = build_web_prompt("", true);
        assert!(p_exp.contains("Outpaint"));
        assert!(p_exp.contains("#FF00FF"));

        let cfg = WebBridgeConfig { target: WebBridgeTarget::Gemini, ..WebBridgeConfig::default() };
        assert_eq!(cfg.active_url(), GEMINI_WEB_URL);
        let custom = WebBridgeConfig { target: WebBridgeTarget::Custom, custom_url: "https://example.com/ai".into(), ..WebBridgeConfig::default() };
        assert_eq!(custom.active_url(), "https://example.com/ai");
    }

    #[test]
    fn export_writes_all_bridge_files() {
        let png = crate::chatgpt::encode_rgba_png(2, 2, &[255u8; 16]).unwrap();
        let exported = export_session_files(&png, &png, &png, "test prompt").unwrap();
        assert!(exported.guide_path.is_file());
        assert!(exported.original_path.is_file());
        assert!(exported.mask_path.is_file());
        assert_eq!(std::fs::read_to_string(&exported.prompt_path).unwrap(), "test prompt");
        let _ = std::fs::remove_dir_all(&exported.folder);
    }
}
