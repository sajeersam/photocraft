//! Built-in **Local AI** plug-in client (100% free & unlimited, no API key required).
//!
//! Powers **Generative Fill** (`edit.generativeFill`) and **Generative Expand**
//! (`edit.generativeExpand`) through a local or remote (e.g. Google Colab tunnel) Stable
//! Diffusion / FLUX server:
//!
//! - **Automatic1111 / Forge / SD.Next WebUI** (`POST /sdapi/v1/img2img`)
//! - **ComfyUI** (`POST /upload/image`, `POST /prompt`, `GET /history/{id}`, `GET /view`)
//!
//! Settings live in `<config_dir>/photocraft/local_ai_plugin.json`.

use std::sync::{OnceLock, RwLock};

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::chatgpt::{self, ConnectionStatus, DecodedImage};

/// Default Automatic1111 / Forge WebUI URL.
pub const DEFAULT_A1111_URL: &str = "http://127.0.0.1:7860";

/// Default ComfyUI server URL.
pub const DEFAULT_COMFYUI_URL: &str = "http://127.0.0.1:8188";

/// Default negative prompt for local diffusion models.
pub const DEFAULT_NEGATIVE_PROMPT: &str = "blurry, low quality, artifacts, distorted, watermark, text";

/// Maximum side sent to local diffusion servers (multiple of 8).
const MAX_LOCAL_SIDE: u32 = 1024;

/// Supported local diffusion server backends.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LocalAiBackend {
    #[default]
    A1111,
    ComfyUi,
}

impl LocalAiBackend {
    /// Parses a backend identifier (`"a1111"`, `"webui"`, `"forge"`, `"comfyui"`, `"comfy"`).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "a1111" | "automatic1111" | "webui" | "forge" | "sdnext" => Some(Self::A1111),
            "comfyui" | "comfy" => Some(Self::ComfyUi),
            _ => None,
        }
    }

    /// Stable machine identifier.
    pub fn id(self) -> &'static str {
        match self {
            Self::A1111 => "a1111",
            Self::ComfyUi => "comfyui",
        }
    }

    /// Human-readable label.
    pub fn label(self) -> &'static str {
        match self {
            Self::A1111 => "Automatic1111 / Forge WebUI",
            Self::ComfyUi => "ComfyUI",
        }
    }

    /// Default localhost URL for this backend.
    pub fn default_url(self) -> &'static str {
        match self {
            Self::A1111 => DEFAULT_A1111_URL,
            Self::ComfyUi => DEFAULT_COMFYUI_URL,
        }
    }
}

/// Persistent configuration for the built-in Local AI plug-in.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LocalAiConfig {
    /// Server type (`a1111` or `comfyui`).
    #[serde(default)]
    pub backend: LocalAiBackend,
    /// Server base URL (localhost or Google Colab tunnel URL).
    #[serde(default = "default_base_url")]
    pub base_url: String,
    /// Optional checkpoint filename. Empty uses the active/first checkpoint on the server.
    #[serde(default)]
    pub model: String,
    /// Negative prompt for diffusion sampling.
    #[serde(default = "default_negative_prompt")]
    pub negative_prompt: String,
    /// Sampling steps (`1..=150`).
    #[serde(default = "default_steps")]
    pub steps: u32,
    /// Classifier-free guidance scale (`1.0..=30.0`).
    #[serde(default = "default_cfg_scale")]
    pub cfg_scale: f32,
    /// Inpaint denoising strength (`0.05..=1.0`).
    #[serde(default = "default_denoising")]
    pub denoising_strength: f32,
    /// Number of variations to generate (`1..=4`).
    #[serde(default = "default_variations")]
    pub variations: u8,
}

fn default_base_url() -> String {
    DEFAULT_A1111_URL.to_string()
}

fn default_negative_prompt() -> String {
    DEFAULT_NEGATIVE_PROMPT.to_string()
}

fn default_steps() -> u32 {
    25
}

fn default_cfg_scale() -> f32 {
    7.0
}

fn default_denoising() -> f32 {
    0.85
}

fn default_variations() -> u8 {
    2
}

impl Default for LocalAiConfig {
    fn default() -> Self {
        Self {
            backend: LocalAiBackend::A1111,
            base_url: default_base_url(),
            model: String::new(),
            negative_prompt: default_negative_prompt(),
            steps: default_steps(),
            cfg_scale: default_cfg_scale(),
            denoising_strength: default_denoising(),
            variations: default_variations(),
        }
    }
}

impl LocalAiConfig {
    /// Whether a server URL is configured (Local AI requires no API key).
    pub fn is_configured(&self) -> bool {
        !self.base_url.trim().is_empty()
    }

    /// Normalizes fields and clamps numeric parameters into safe ranges.
    pub fn sanitized(mut self) -> Self {
        self.base_url = self.base_url.trim().trim_end_matches('/').to_string();
        if self.base_url.is_empty() {
            self.base_url = self.backend.default_url().to_string();
        }
        self.model = self.model.trim().to_string();
        self.negative_prompt = self.negative_prompt.trim().to_string();
        self.steps = self.steps.clamp(1, 150);
        self.cfg_scale = if self.cfg_scale.is_finite() { self.cfg_scale.clamp(1.0, 30.0) } else { default_cfg_scale() };
        self.denoising_strength = if self.denoising_strength.is_finite() { self.denoising_strength.clamp(0.05, 1.0) } else { default_denoising() };
        self.variations = self.variations.clamp(chatgpt::MIN_VARIATIONS, chatgpt::MAX_VARIATIONS);
        self
    }

    /// JSON summary returned by `plugin.localai.settings`.
    pub fn public_json(&self) -> Value {
        json!({
            "configured": self.is_configured(),
            "backend": self.backend.id(),
            "backendLabel": self.backend.label(),
            "baseUrl": self.base_url,
            "model": self.model,
            "negativePrompt": self.negative_prompt,
            "steps": self.steps,
            "cfgScale": self.cfg_scale,
            "denoisingStrength": self.denoising_strength,
            "variations": self.variations,
        })
    }
}

/// Parameters for a Local AI inpainting / outpainting request.
#[derive(Clone, Debug)]
pub struct LocalAiEditRequest {
    pub image_png: Vec<u8>,
    pub mask_bw_png: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub prompt: String,
    pub negative_prompt: String,
    pub model: String,
    pub steps: u32,
    pub cfg_scale: f32,
    pub denoising_strength: f32,
    pub variations: u8,
    pub is_expand: bool,
}

static STORE: OnceLock<RwLock<LocalAiConfig>> = OnceLock::new();

fn store() -> &'static RwLock<LocalAiConfig> {
    STORE.get_or_init(|| RwLock::new(load_from_disk().unwrap_or_default().sanitized()))
}

/// Returns the current Local AI plug-in configuration.
pub fn config() -> LocalAiConfig {
    store().read().map(|g| g.clone()).unwrap_or_default()
}

/// Updates the Local AI plug-in configuration in memory and optionally persists it on disk.
pub fn set_config(next: LocalAiConfig, persist: bool) -> Result<LocalAiConfig, String> {
    let clean = next.sanitized();
    if let Ok(mut guard) = store().write() {
        *guard = clean.clone();
    }
    if persist {
        save_to_disk(&clean)?;
    }
    Ok(clean)
}

/// Whether the Local AI plug-in has a configured server URL.
pub fn is_configured() -> bool {
    config().is_configured()
}

#[cfg(not(target_arch = "wasm32"))]
fn config_file_path() -> Option<std::path::PathBuf> {
    dirs::config_dir().map(|dir| dir.join("photocraft").join("local_ai_plugin.json"))
}

#[cfg(not(target_arch = "wasm32"))]
fn load_from_disk() -> Option<LocalAiConfig> {
    let path = config_file_path()?;
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

#[cfg(target_arch = "wasm32")]
fn load_from_disk() -> Option<LocalAiConfig> {
    None
}

#[cfg(not(target_arch = "wasm32"))]
fn save_to_disk(cfg: &LocalAiConfig) -> Result<(), String> {
    let Some(path) = config_file_path() else {
        return Err("Could not locate OS config directory for Local AI plug-in settings.".into());
    };
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("Failed to create config directory: {e}"))?;
    }
    let body = serde_json::to_string_pretty(cfg).map_err(|e| format!("Failed to serialize Local AI config: {e}"))?;
    std::fs::write(&path, body).map_err(|e| format!("Failed to write Local AI config: {e}"))?;
    Ok(())
}

#[cfg(target_arch = "wasm32")]
fn save_to_disk(_cfg: &LocalAiConfig) -> Result<(), String> {
    Ok(())
}

/// Computes diffusion-friendly `(width, height)` snapped to multiples of 8 and capped at `MAX_LOCAL_SIDE`.
pub fn diffusion_dimensions(width: u32, height: u32) -> (u32, u32) {
    let (mut w, mut h) = (width.max(64), height.max(64));
    let max_side = w.max(h);
    if max_side > MAX_LOCAL_SIDE {
        let scale = f64::from(MAX_LOCAL_SIDE) / f64::from(max_side);
        w = ((f64::from(w) * scale).round() as u32).max(64);
        h = ((f64::from(h) * scale).round() as u32).max(64);
    }
    let snap8 = |v: u32| ((v + 4) / 8 * 8).clamp(64, MAX_LOCAL_SIDE);
    (snap8(w), snap8(h))
}

#[cfg(not(target_arch = "wasm32"))]
fn http_agent(timeout_secs: u64) -> ureq::Agent {
    let config = ureq::Agent::config_builder().timeout_global(Some(std::time::Duration::from_secs(timeout_secs))).http_status_as_error(false).build();
    config.into()
}

/// Tests reachability of the configured Local AI server (`A1111` or `ComfyUI`).
#[cfg(not(target_arch = "wasm32"))]
pub fn test_connection(cfg: &LocalAiConfig) -> Result<ConnectionStatus, String> {
    let clean = cfg.clone().sanitized();
    let agent = http_agent(15);
    match clean.backend {
        LocalAiBackend::A1111 => test_a1111(&agent, &clean),
        LocalAiBackend::ComfyUi => test_comfyui(&agent, &clean),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn test_a1111(agent: &ureq::Agent, cfg: &LocalAiConfig) -> Result<ConnectionStatus, String> {
    let url = format!("{}/sdapi/v1/sd-models", cfg.base_url);
    let mut resp = agent.get(&url).call().map_err(|e| {
        format!(
            "Could not connect to Automatic1111 / Forge at {} ({e}). Start WebUI with `--api` (e.g. `webui-user.bat` with `COMMANDLINE_ARGS=--api`).",
            cfg.base_url
        )
    })?;
    let status = resp.status().as_u16();
    let body = resp.body_mut().read_to_string().unwrap_or_default();
    if !(200..300).contains(&status) {
        return Err(format!("Automatic1111 returned HTTP {status}. Make sure `--api` is enabled."));
    }
    let models: Vec<String> = serde_json::from_str::<Value>(&body)
        .ok()
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default()
        .iter()
        .filter_map(|m| m.get("title").or_else(|| m.get("model_name")).and_then(Value::as_str).map(str::to_string))
        .collect();
    let count = models.len();
    let model_available = cfg.model.is_empty() || models.iter().any(|m| m == &cfg.model);
    let msg = if count > 0 {
        format!("Connected to Automatic1111 / Forge ({count} checkpoints available).")
    } else {
        "Connected to Automatic1111 / Forge API.".to_string()
    };
    Ok(ConnectionStatus { ok: true, model_count: count, model_available, message: msg })
}

#[cfg(not(target_arch = "wasm32"))]
fn test_comfyui(agent: &ureq::Agent, cfg: &LocalAiConfig) -> Result<ConnectionStatus, String> {
    let url = format!("{}/object_info/CheckpointLoaderSimple", cfg.base_url);
    let mut resp = agent.get(&url).call().map_err(|e| {
        format!("Could not connect to ComfyUI at {} ({e}). Make sure ComfyUI is running locally or via your tunnel URL.", cfg.base_url)
    })?;
    let status = resp.status().as_u16();
    let body = resp.body_mut().read_to_string().unwrap_or_default();
    if !(200..300).contains(&status) {
        return Err(format!("ComfyUI returned HTTP {status} from {url}."));
    }
    let models = extract_comfyui_checkpoints(&body);
    let model_available = cfg.model.is_empty() || models.iter().any(|m| m == &cfg.model);
    let msg = match models.first() {
        Some(first) => format!("Connected to ComfyUI ({} checkpoints; default: {first}).", models.len()),
        None => "Connected to ComfyUI server.".to_string(),
    };
    Ok(ConnectionStatus { ok: true, model_count: models.len(), model_available, message: msg })
}

fn extract_comfyui_checkpoints(body: &str) -> Vec<String> {
    let Ok(val) = serde_json::from_str::<Value>(body) else { return Vec::new() };
    let Some(list) = val.pointer("/CheckpointLoaderSimple/input/required/ckpt_name/0").and_then(Value::as_array) else {
        return Vec::new();
    };
    list.iter().filter_map(Value::as_str).map(str::to_string).collect()
}

/// Runs a Local AI inpainting / outpainting request against Automatic1111 or ComfyUI.
#[cfg(not(target_arch = "wasm32"))]
pub fn edit_images(cfg: &LocalAiConfig, req: &LocalAiEditRequest) -> Result<Vec<DecodedImage>, String> {
    let clean = cfg.clone().sanitized();
    let agent = http_agent(300);
    match clean.backend {
        LocalAiBackend::A1111 => edit_a1111(&agent, &clean, req),
        LocalAiBackend::ComfyUi => edit_comfyui(&agent, &clean, req),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn edit_a1111(agent: &ureq::Agent, cfg: &LocalAiConfig, req: &LocalAiEditRequest) -> Result<Vec<DecodedImage>, String> {
    let b64 = base64::engine::general_purpose::STANDARD;
    let (w, h) = diffusion_dimensions(req.width, req.height);
    let n = req.variations.clamp(chatgpt::MIN_VARIATIONS, chatgpt::MAX_VARIATIONS);
    let denoise = if req.is_expand { req.denoising_strength.max(0.9) } else { req.denoising_strength };
    let inpaint_fill = if req.is_expand { 2 } else { 1 };

    let mut payload = json!({
        "init_images": [b64.encode(&req.image_png)],
        "mask": b64.encode(&req.mask_bw_png),
        "prompt": req.prompt,
        "negative_prompt": req.negative_prompt,
        "steps": req.steps.clamp(1, 150),
        "cfg_scale": req.cfg_scale.clamp(1.0, 30.0),
        "denoising_strength": denoise.clamp(0.05, 1.0),
        "batch_size": n,
        "n_iter": 1,
        "width": w,
        "height": h,
        "resize_mode": 0,
        "mask_blur": 4,
        "inpainting_fill": inpaint_fill,
        "inpaint_full_res": false,
        "inpainting_mask_invert": 0,
    });
    if !req.model.trim().is_empty()
        && let Some(obj) = payload.as_object_mut()
    {
        obj.insert("override_settings".into(), json!({"sd_model_checkpoint": req.model.trim()}));
    }

    let url = format!("{}/sdapi/v1/img2img", cfg.base_url);
    let body_str = serde_json::to_string(&payload).map_err(|e| format!("Failed to encode A1111 request: {e}"))?;
    let mut resp = agent
        .post(&url)
        .header("Content-Type", "application/json")
        .send(body_str)
        .map_err(|e| format!("Failed to contact Automatic1111 at {} ({e}). Ensure WebUI is running with `--api`.", cfg.base_url))?;
    let status = resp.status().as_u16();
    let resp_text = resp.body_mut().read_to_string().unwrap_or_default();
    if !(200..300).contains(&status) {
        return Err(format!("Automatic1111 returned HTTP {status}: {}", resp_text.chars().take(240).collect::<String>()));
    }
    parse_a1111_images(&resp_text, usize::from(n))
}

fn parse_a1111_images(resp_text: &str, max_count: usize) -> Result<Vec<DecodedImage>, String> {
    let val: Value = serde_json::from_str(resp_text).map_err(|e| format!("Invalid JSON from Automatic1111: {e}"))?;
    let Some(items) = val.get("images").and_then(Value::as_array) else {
        return Err("Automatic1111 response did not contain an `images` array.".into());
    };
    let b64 = base64::engine::general_purpose::STANDARD;
    let mut out = Vec::new();
    for item in items.iter().take(max_count) {
        let Some(raw) = item.as_str() else { continue };
        let stripped = raw.split_once(',').map_or(raw, |(_, rest)| rest);
        let bytes = b64.decode(stripped.trim()).map_err(|e| format!("Failed to decode base64 image from Automatic1111: {e}"))?;
        out.push(chatgpt::decode_api_image(&bytes)?);
    }
    if out.is_empty() {
        return Err("Automatic1111 returned no generated images.".into());
    }
    Ok(out)
}

#[cfg(not(target_arch = "wasm32"))]
fn upload_comfy_image(agent: &ureq::Agent, base_url: &str, filename: &str, png_bytes: &[u8]) -> Result<String, String> {
    let boundary = "----PhotoCraftComfyBoundary7a9c";
    let mut body = Vec::with_capacity(png_bytes.len() + 512);
    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(b"Content-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n");
    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(format!("Content-Disposition: form-data; name=\"image\"; filename=\"{filename}\"\r\nContent-Type: image/png\r\n\r\n").as_bytes());
    body.extend_from_slice(png_bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

    let url = format!("{base_url}/upload/image");
    let mut resp = agent
        .post(&url)
        .header("Content-Type", &format!("multipart/form-data; boundary={boundary}"))
        .send(body)
        .map_err(|e| format!("Failed to upload image to ComfyUI ({e})."))?;
    let status = resp.status().as_u16();
    let text = resp.body_mut().read_to_string().unwrap_or_default();
    if !(200..300).contains(&status) {
        return Err(format!("ComfyUI image upload failed (HTTP {status}): {}", text.chars().take(200).collect::<String>()));
    }
    let val: Value = serde_json::from_str(&text).map_err(|e| format!("Invalid ComfyUI upload response: {e}"))?;
    val.get("name").and_then(Value::as_str).map(str::to_string).ok_or_else(|| "ComfyUI upload response missing `name`.".into())
}

#[cfg(not(target_arch = "wasm32"))]
fn resolve_comfy_checkpoint(agent: &ureq::Agent, cfg: &LocalAiConfig, requested: &str) -> Result<String, String> {
    let trimmed = requested.trim();
    if !trimmed.is_empty() {
        return Ok(trimmed.to_string());
    }
    let url = format!("{}/object_info/CheckpointLoaderSimple", cfg.base_url);
    let mut resp = agent.get(&url).call().map_err(|e| format!("Could not query ComfyUI checkpoints ({e})."))?;
    let body = resp.body_mut().read_to_string().unwrap_or_default();
    extract_comfyui_checkpoints(&body)
        .into_iter()
        .next()
        .ok_or_else(|| "No checkpoints found in ComfyUI. Place a Stable Diffusion / SDXL checkpoint in ComfyUI's `models/checkpoints` folder or set Checkpoint in Local AI Settings.".into())
}

/// Builds a standard ComfyUI API workflow using built-in core inpainting nodes.
pub fn build_comfyui_inpaint_workflow(
    checkpoint: &str,
    image_name: &str,
    mask_name: &str,
    req: &LocalAiEditRequest,
    seed: u64,
) -> Value {
    let denoise = if req.is_expand { req.denoising_strength.max(0.9) } else { req.denoising_strength };
    json!({
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": { "ckpt_name": checkpoint }
        },
        "2": {
            "class_type": "CLIPTextEncode",
            "inputs": { "text": req.prompt, "clip": ["1", 1] }
        },
        "3": {
            "class_type": "CLIPTextEncode",
            "inputs": { "text": req.negative_prompt, "clip": ["1", 1] }
        },
        "4": {
            "class_type": "LoadImage",
            "inputs": { "image": image_name }
        },
        "5": {
            "class_type": "LoadImage",
            "inputs": { "image": mask_name }
        },
        "6": {
            "class_type": "ImageToMask",
            "inputs": { "image": ["5", 0], "channel": "red" }
        },
        "7": {
            "class_type": "VAEEncodeForInpaint",
            "inputs": {
                "pixels": ["4", 0],
                "vae": ["1", 2],
                "mask": ["6", 0],
                "grow_mask_by": 6
            }
        },
        "8": {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed,
                "steps": req.steps.clamp(1, 150),
                "cfg": req.cfg_scale.clamp(1.0, 30.0),
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": denoise.clamp(0.05, 1.0),
                "model": ["1", 0],
                "positive": ["2", 0],
                "negative": ["3", 0],
                "latent_image": ["7", 0]
            }
        },
        "9": {
            "class_type": "VAEDecode",
            "inputs": { "samples": ["8", 0], "vae": ["1", 2] }
        },
        "10": {
            "class_type": "SaveImage",
            "inputs": { "filename_prefix": "photocraft_gen", "images": ["9", 0] }
        }
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn edit_comfyui(agent: &ureq::Agent, cfg: &LocalAiConfig, req: &LocalAiEditRequest) -> Result<Vec<DecodedImage>, String> {
    let checkpoint = resolve_comfy_checkpoint(agent, cfg, &req.model)?;
    let image_name = upload_comfy_image(agent, &cfg.base_url, "photocraft_input.png", &req.image_png)?;
    let mask_name = upload_comfy_image(agent, &cfg.base_url, "photocraft_mask.png", &req.mask_bw_png)?;

    let base_seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(42, |d| (d.as_millis() as u64) & 0x7FFF_FFFF);
    let n = req.variations.clamp(chatgpt::MIN_VARIATIONS, chatgpt::MAX_VARIATIONS);
    let mut results = Vec::with_capacity(usize::from(n));

    for idx in 0..u64::from(n) {
        let workflow = build_comfyui_inpaint_workflow(&checkpoint, &image_name, &mask_name, req, base_seed.wrapping_add(idx * 1009));
        let prompt_id = submit_comfy_prompt(agent, &cfg.base_url, workflow)?;
        let (filename, subfolder, img_type) = poll_comfy_output(agent, &cfg.base_url, &prompt_id)?;
        let decoded = download_comfy_image(agent, &cfg.base_url, &filename, &subfolder, &img_type)?;
        results.push(decoded);
    }
    Ok(results)
}

#[cfg(not(target_arch = "wasm32"))]
fn submit_comfy_prompt(agent: &ureq::Agent, base_url: &str, workflow: Value) -> Result<String, String> {
    let url = format!("{base_url}/prompt");
    let body = serde_json::to_string(&json!({"prompt": workflow, "client_id": "photocraft"})).map_err(|e| format!("Failed to serialize ComfyUI prompt: {e}"))?;
    let mut resp = agent.post(&url).header("Content-Type", "application/json").send(body).map_err(|e| format!("Failed to submit ComfyUI prompt ({e})."))?;
    let status = resp.status().as_u16();
    let text = resp.body_mut().read_to_string().unwrap_or_default();
    if !(200..300).contains(&status) {
        return Err(format!("ComfyUI rejected workflow (HTTP {status}): {}", text.chars().take(240).collect::<String>()));
    }
    let val: Value = serde_json::from_str(&text).map_err(|e| format!("Invalid ComfyUI prompt response: {e}"))?;
    val.get("prompt_id").and_then(Value::as_str).map(str::to_string).ok_or_else(|| "ComfyUI response missing `prompt_id`.".into())
}

#[cfg(not(target_arch = "wasm32"))]
fn poll_comfy_output(agent: &ureq::Agent, base_url: &str, prompt_id: &str) -> Result<(String, String, String), String> {
    let url = format!("{base_url}/history/{prompt_id}");
    for _ in 0..240 {
        let mut resp = agent.get(&url).call().map_err(|e| format!("Failed polling ComfyUI history ({e})."))?;
        let text = resp.body_mut().read_to_string().unwrap_or_default();
        if let Ok(val) = serde_json::from_str::<Value>(&text)
            && let Some(entry) = val.get(prompt_id)
        {
            if entry.pointer("/status/status_str").and_then(Value::as_str) == Some("error") {
                return Err("ComfyUI reported an execution error while running the inpainting workflow.".into());
            }
            if let Some(found) = find_first_comfy_image(entry) {
                return Ok(found);
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
    Err("Timed out waiting for ComfyUI to finish image generation.".into())
}

fn find_first_comfy_image(entry: &Value) -> Option<(String, String, String)> {
    let outputs = entry.get("outputs")?.as_object()?;
    for node_out in outputs.values() {
        let Some(images) = node_out.get("images").and_then(Value::as_array) else { continue };
        for img in images {
            if let Some(filename) = img.get("filename").and_then(Value::as_str) {
                let subfolder = img.get("subfolder").and_then(Value::as_str).unwrap_or("").to_string();
                let img_type = img.get("type").and_then(Value::as_str).unwrap_or("output").to_string();
                return Some((filename.to_string(), subfolder, img_type));
            }
        }
    }
    None
}

#[cfg(not(target_arch = "wasm32"))]
fn download_comfy_image(agent: &ureq::Agent, base_url: &str, filename: &str, subfolder: &str, img_type: &str) -> Result<DecodedImage, String> {
    let url = format!(
        "{base_url}/view?filename={}&subfolder={}&type={}",
        percent_encode(filename),
        percent_encode(subfolder),
        percent_encode(img_type)
    );
    let mut resp = agent.get(&url).call().map_err(|e| format!("Failed to download ComfyUI image ({e})."))?;
    let status = resp.status().as_u16();
    let bytes = resp.body_mut().read_to_vec().map_err(|e| format!("Failed reading ComfyUI image bytes: {e}"))?;
    if !(200..300).contains(&status) {
        return Err(format!("ComfyUI image view returned HTTP {status}."));
    }
    chatgpt::decode_api_image(&bytes)
}

fn percent_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for b in input.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(char::from(b));
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

#[cfg(target_arch = "wasm32")]
pub fn test_connection(_cfg: &LocalAiConfig) -> Result<ConnectionStatus, String> {
    Err("Local AI plug-in requires the native desktop build of PhotoCraft.".into())
}

#[cfg(target_arch = "wasm32")]
pub fn edit_images(_cfg: &LocalAiConfig, _req: &LocalAiEditRequest) -> Result<Vec<DecodedImage>, String> {
    Err("Local AI plug-in requires the native desktop build of PhotoCraft.".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read as _, Write as _};
    use std::net::TcpListener;

    fn solid_png(w: u32, h: u32, rgba: [u8; 4]) -> Vec<u8> {
        let mut buf = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            buf.extend_from_slice(&rgba);
        }
        chatgpt::encode_rgba_png(w, h, &buf).unwrap()
    }

    fn read_http_request(stream: &mut std::net::TcpStream) -> String {
        stream.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
        let mut buf = Vec::new();
        let mut tmp = [0u8; 4096];
        let mut header_end: Option<usize> = None;
        let mut content_length: usize = 0;
        loop {
            let n = stream.read(&mut tmp).unwrap_or(0);
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&tmp[..n]);
            if header_end.is_none()
                && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
            {
                header_end = Some(pos + 4);
                let headers = String::from_utf8_lossy(&buf[..pos]);
                for line in headers.lines() {
                    if let Some((k, v)) = line.split_once(':')
                        && k.trim().eq_ignore_ascii_case("content-length")
                    {
                        content_length = v.trim().parse::<usize>().unwrap_or(0);
                    }
                }
            }
            if let Some(end) = header_end
                && buf.len() >= end + content_length
            {
                break;
            }
        }
        String::from_utf8_lossy(&buf).into_owned()
    }

    #[test]
    fn sanitize_and_dimensions() {
        let cfg = LocalAiConfig {
            backend: LocalAiBackend::ComfyUi,
            base_url: "  ".into(),
            steps: 500,
            cfg_scale: 99.0,
            denoising_strength: 0.01,
            variations: 9,
            ..LocalAiConfig::default()
        }
        .sanitized();
        assert_eq!(cfg.base_url, DEFAULT_COMFYUI_URL);
        assert_eq!(cfg.steps, 150);
        assert_eq!(cfg.cfg_scale, 30.0);
        assert_eq!(cfg.denoising_strength, 0.05);
        assert_eq!(cfg.variations, chatgpt::MAX_VARIATIONS);

        assert_eq!(diffusion_dimensions(513, 255), (512, 256));
        assert_eq!(diffusion_dimensions(2048, 1024), (1024, 512));
    }

    #[test]
    fn a1111_connection_and_edit_mock() {
        let b64 = base64::engine::general_purpose::STANDARD;
        let out_png = solid_png(16, 16, [12, 200, 44, 255]);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        std::thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let req = read_http_request(&mut stream);
                let body = if req.starts_with("GET /sdapi/v1/sd-models") {
                    json!([{"title": "sdxl_inpaint.safetensors"}]).to_string()
                } else {
                    json!({"images": [b64.encode(&out_png)]}).to_string()
                };
                let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                let _ = stream.write_all(resp.as_bytes());
            }
        });

        let cfg = LocalAiConfig { backend: LocalAiBackend::A1111, base_url: format!("http://{addr}"), ..LocalAiConfig::default() };
        let status = test_connection(&cfg).unwrap();
        assert!(status.ok);
        assert!(status.message.contains("1 checkpoints"));

        let req = LocalAiEditRequest {
            image_png: solid_png(16, 16, [255, 255, 255, 255]),
            mask_bw_png: solid_png(16, 16, [255, 255, 255, 255]),
            width: 64,
            height: 64,
            prompt: "green meadow".into(),
            negative_prompt: "blurry".into(),
            model: String::new(),
            steps: 10,
            cfg_scale: 7.0,
            denoising_strength: 0.85,
            variations: 1,
            is_expand: false,
        };
        let imgs = edit_images(&cfg, &req).unwrap();
        assert_eq!(imgs.len(), 1);
        assert_eq!(imgs[0].rgba[1], 200);
    }

    #[test]
    fn comfyui_connection_and_edit_mock() {
        let out_png = solid_png(16, 16, [30, 60, 240, 255]);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        std::thread::spawn(move || {
            for _ in 0..7 {
                let (mut stream, _) = listener.accept().unwrap();
                let req = read_http_request(&mut stream);
                let first_line = req.lines().next().unwrap_or("");
                if first_line.starts_with("GET /object_info/CheckpointLoaderSimple") {
                    let body = json!({"CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["sdxl_base.safetensors"]]}}}}).to_string();
                    let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                    let _ = stream.write_all(resp.as_bytes());
                } else if first_line.starts_with("POST /upload/image") {
                    let body = json!({"name": "uploaded.png"}).to_string();
                    let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                    let _ = stream.write_all(resp.as_bytes());
                } else if first_line.starts_with("POST /prompt") {
                    let body = json!({"prompt_id": "job-123"}).to_string();
                    let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                    let _ = stream.write_all(resp.as_bytes());
                } else if first_line.starts_with("GET /history/job-123") {
                    let body = json!({"job-123": {"outputs": {"10": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}}}}).to_string();
                    let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                    let _ = stream.write_all(resp.as_bytes());
                } else if first_line.starts_with("GET /view") {
                    let header = format!("HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", out_png.len());
                    let _ = stream.write_all(header.as_bytes());
                    let _ = stream.write_all(&out_png);
                }
            }
        });

        let cfg = LocalAiConfig { backend: LocalAiBackend::ComfyUi, base_url: format!("http://{addr}"), ..LocalAiConfig::default() };
        let status = test_connection(&cfg).unwrap();
        assert!(status.ok);
        assert!(status.message.contains("sdxl_base.safetensors"));

        let req = LocalAiEditRequest {
            image_png: solid_png(16, 16, [255, 255, 255, 255]),
            mask_bw_png: solid_png(16, 16, [255, 255, 255, 255]),
            width: 64,
            height: 64,
            prompt: "blue ocean".into(),
            negative_prompt: String::new(),
            model: String::new(),
            steps: 10,
            cfg_scale: 7.0,
            denoising_strength: 0.85,
            variations: 1,
            is_expand: true,
        };
        let imgs = edit_images(&cfg, &req).unwrap();
        assert_eq!(imgs.len(), 1);
        assert_eq!(imgs[0].rgba[2], 240);
    }
}
