//! Generative layer commands and built-in AI plug-ins (Web Bridge, Local AI, ChatGPT, Gemini):
//!
//! - `edit.generativeFill`: Generative Fill on the active selection.
//! - `edit.generativeExpand`: Generative Expand (outpaint expanded canvas borders).
//! - `layer.generative.selectVariation`: Switch the shown variation of a generative layer.
//! - `plugin.webbridge.settings`: Configure the zero-API-cost ChatGPT Go / Gemini Pro Web Bridge.
//! - `plugin.localai.settings`: Configure the free Local AI server (Automatic1111 / ComfyUI).
//! - `plugin.chatgpt.settings`: Inspect, save, test, or sign out of the ChatGPT / OpenAI plug-in.
//! - `plugin.gemini.settings`: Inspect, save, test, or sign out of the Google Gemini plug-in.
//!
//! Like a smart object, a generative layer is its own kind of layer (#17243): a transform moves
//! every variation (`transform_cmds`), painting its pixels is refused until Layer › Rasterize ›
//! Layer makes it a plain pixel layer ([`PAINT_REFUSAL`]), and a PSD keeps the prompt and the
//! variations (`photocraft_io`).

use std::sync::Arc;

use photocraft_color::{ColorMode, PixelFormat};
use photocraft_doc::{DocId, Document, Generative, Layer, LayerId};
use photocraft_geom::Rect;
use photocraft_raster::Surface;
use serde_json::{Value, json};

use crate::chatgpt::{self, ChatGptConfig, EditRequest};
use crate::commands::CommandSpec;
use crate::gemini::{self, GeminiConfig, GeminiEditRequest};
use crate::local_ai::{self, LocalAiBackend, LocalAiConfig, LocalAiEditRequest};
use crate::web_bridge::{self, WebBridgeTarget};
use crate::{EngineError, Result, Session};

/// Generative Fill (menu id already in `menu_catalog.rs`).
pub const GENERATIVE_FILL: &str = "edit.generativeFill";

/// Generative Expand (outpainting beyond the canvas bounds, e.g. from the Crop tool).
pub const GENERATIVE_EXPAND: &str = "edit.generativeExpand";

/// Shows another variation of a generative layer.
pub const SELECT_VARIATION: &str = "layer.generative.selectVariation";

/// Reads or updates the built-in ChatGPT / OpenAI plug-in credentials and model preferences.
pub const CHATGPT_SETTINGS: &str = "plugin.chatgpt.settings";

/// Reads or updates the built-in Google Gemini plug-in credentials and model preferences.
pub const GEMINI_SETTINGS: &str = "plugin.gemini.settings";

/// Reads or updates the built-in Local AI (Automatic1111 / ComfyUI) plug-in settings.
pub const LOCAL_AI_SETTINGS: &str = "plugin.localai.settings";

/// Reads or updates the built-in Web Bridge (ChatGPT Go / Gemini Pro browser) plug-in settings.
pub const WEB_BRIDGE_SETTINGS: &str = "plugin.webbridge.settings";

/// The refusal of a pixel edit (a brush stroke, a fill) on a generative layer: as on a smart
/// object, its pixels are only painted once it is rasterized.
pub const PAINT_REFUSAL: &str =
    "this generative layer must be rasterized before its pixels can be edited (Layer › Rasterize › Layer); its other variations will no longer be available";

/// Maximum longest side sent to the remote image editing API.
const MAX_API_SIDE: u32 = 1536;

/// Built-in generative AI provider.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AiProvider {
    WebBridge,
    LocalAi,
    ChatGpt,
    Gemini,
}

impl AiProvider {
    /// Parses a provider id (`"webbridge"`, `"localai"`, `"chatgpt"`, `"gemini"`).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "webbridge" | "web_bridge" | "web" => Some(Self::WebBridge),
            "localai" | "local_ai" | "local" | "a1111" | "comfyui" => Some(Self::LocalAi),
            "chatgpt" | "openai" => Some(Self::ChatGpt),
            "gemini" | "google" => Some(Self::Gemini),
            _ => None,
        }
    }

    /// Stable machine identifier used in command params and JSON responses.
    pub fn id(self) -> &'static str {
        match self {
            Self::WebBridge => "webbridge",
            Self::LocalAi => "localai",
            Self::ChatGpt => "chatgpt",
            Self::Gemini => "gemini",
        }
    }

    /// Human-readable display label.
    pub fn label(self) -> &'static str {
        match self {
            Self::WebBridge => "Web Bridge",
            Self::LocalAi => "Local AI",
            Self::ChatGpt => "ChatGPT",
            Self::Gemini => "Gemini",
        }
    }

    /// Whether this provider is ready to run without extra sign-in.
    pub fn is_logged_in(self) -> bool {
        match self {
            Self::WebBridge => true,
            Self::LocalAi => local_ai::is_configured(),
            Self::ChatGpt => chatgpt::is_logged_in(),
            Self::Gemini => gemini::is_logged_in(),
        }
    }

    /// Picks the best default provider when the caller did not specify one: uses a signed-in API
    /// provider if configured, otherwise defaults to the free Web Bridge so users can start right
    /// away with their existing ChatGPT Go or Gemini Pro browser subscription.
    pub fn default_active() -> Self {
        if chatgpt::is_logged_in() {
            Self::ChatGpt
        } else if gemini::is_logged_in() {
            Self::Gemini
        } else {
            Self::WebBridge
        }
    }
}

/// Kind of prepared generative request.
#[derive(Clone, Debug)]
pub enum GenerativeJobKind {
    Fill,
    Expand { crop_params: Value },
}

/// Provider-specific payload carried by a [`PreparedGenerativeJob`].
#[derive(Clone, Debug)]
pub enum PreparedBackend {
    ChatGpt {
        config: ChatGptConfig,
        request: EditRequest,
    },
    Gemini {
        config: GeminiConfig,
        request: GeminiEditRequest,
    },
    LocalAi {
        config: LocalAiConfig,
        request: LocalAiEditRequest,
    },
    WebBridge {
        target: WebBridgeTarget,
        guide_width: u32,
        guide_height: u32,
        guide_rgba: Vec<u8>,
        guide_png: Vec<u8>,
        original_png: Vec<u8>,
        mask_bw_png: Vec<u8>,
        web_prompt: String,
    },
}

/// Self-contained generative job prepared from the active document.
///
/// The expensive HTTP call ([`run_prepared_job`]) takes only this struct so desktop builds can run
/// it on a background thread without blocking the UI, then land the result on the main thread with
/// [`apply_generative_result`].
#[derive(Clone, Debug)]
pub struct PreparedGenerativeJob {
    pub kind: GenerativeJobKind,
    pub doc_id: DocId,
    pub prompt: String,
    pub layer_name: String,
    pub target_rect: Rect,
    pub mask_alpha: Vec<f32>,
    pub format: PixelFormat,
    pub backend: PreparedBackend,
}

impl PreparedGenerativeJob {
    /// Which AI provider this prepared job targets.
    pub fn provider(&self) -> AiProvider {
        match &self.backend {
            PreparedBackend::ChatGpt { .. } => AiProvider::ChatGpt,
            PreparedBackend::Gemini { .. } => AiProvider::Gemini,
            PreparedBackend::LocalAi { .. } => AiProvider::LocalAi,
            PreparedBackend::WebBridge { .. } => AiProvider::WebBridge,
        }
    }

    /// The model or destination id this prepared job targets.
    pub fn model(&self) -> &str {
        match &self.backend {
            PreparedBackend::ChatGpt { request, .. } => &request.model,
            PreparedBackend::Gemini { request, .. } => &request.model,
            PreparedBackend::LocalAi { config, request } => {
                if request.model.is_empty() { config.backend.label() } else { &request.model }
            }
            PreparedBackend::WebBridge { target, .. } => target.label(),
        }
    }
}

/// The generative layer `p` names (`layer`: an id, or a name or other selector as every layer
/// command takes it), or the active layer when `p` names none; `None` when that layer is not a
/// generative layer. A `layer` that names no layer is an error, never the active layer.
fn generative_target(s: &Session, p: &Value) -> Result<Option<LayerId>> {
    let Some(st) = s.active() else { return Ok(None) };
    let id = match crate::commands::explicit_layer(s, p)? {
        Some(id) => id,
        None => match st.active_layer {
            Some(id) => id,
            None => return Ok(None),
        },
    };
    Ok(st.doc.layer(id).is_some_and(|l| l.generative.is_some()).then_some(id))
}

impl Session {
    /// The active layer when it is a generative layer, for the Properties panel's variations.
    pub fn generative_layer(&self) -> Option<LayerId> {
        generative_target(self, &Value::Null).ok().flatten()
    }
}

/// Showing another variation replaces the layer's pixels, so a pixel lock or Lock All on the
/// layer or a group around it refuses it, as it refuses painting.
fn check_unlocked(s: &Session, layer: LayerId) -> Result<()> {
    let st = s.active().ok_or(EngineError::NoDocument)?;
    super::enabled::check_pixels_unlocked(&st.doc, layer)
}

fn select_enabled(s: &Session) -> std::result::Result<(), String> {
    let layer = s.generative_layer().ok_or_else(|| "the active layer is not a generative layer".to_string())?;
    check_unlocked(s, layer).map_err(|e| e.to_string())
}

fn mode_supported(mode: ColorMode) -> std::result::Result<(), String> {
    match mode {
        ColorMode::Indexed => Err("AI generative tools are not available in Indexed Color mode".into()),
        ColorMode::Bitmap => Err("AI generative tools are not available in Bitmap mode".into()),
        ColorMode::Multichannel => Err("AI generative tools are not available in Multichannel mode".into()),
        _ => Ok(()),
    }
}

fn selection_bounds_on_canvas(doc: &Document) -> Option<Rect> {
    let sel = doc.selection.as_ref()?;
    let canvas = doc.bounds();
    let bounds = if sel.default_pixel().first().is_some_and(|v| *v > 0.0) { canvas } else { sel.content_bounds().intersect(&canvas) };
    (!bounds.is_empty()).then_some(bounds)
}

/// Enabled rule for `edit.generativeFill`: requires an open document in a supported mode and a
/// non-empty pixel selection on the canvas.
pub fn fill_enabled(s: &Session) -> std::result::Result<(), String> {
    let st = s.active().ok_or_else(|| "no document open".to_string())?;
    mode_supported(st.doc.mode)?;
    if selection_bounds_on_canvas(&st.doc).is_none() {
        return Err("make a selection before running AI Fill".into());
    }
    Ok(())
}

/// Enabled rule for `edit.generativeExpand`: requires an open document in a supported mode.
pub fn expand_enabled(s: &Session) -> std::result::Result<(), String> {
    let st = s.active().ok_or_else(|| "no document open".to_string())?;
    mode_supported(st.doc.mode)
}

fn always_enabled(_: &Session) -> std::result::Result<(), String> {
    Ok(())
}

fn layer_title(prefix: &str, prompt: &str) -> String {
    let trimmed = prompt.trim();
    if trimmed.is_empty() {
        return prefix.to_string();
    }
    let snippet: String = trimmed.chars().take(36).collect();
    if trimmed.chars().count() > 36 { format!("{prefix}: {snippet}…") } else { format!("{prefix}: {snippet}") }
}

fn resolve_provider(cmd: &str, p: &Value) -> Result<AiProvider> {
    let Some(raw) = p.get("provider").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(AiProvider::default_active());
    };
    AiProvider::parse(raw).ok_or_else(|| EngineError::BadParams {
        cmd: cmd.into(),
        msg: format!("unknown AI provider `{raw}` (expected `webbridge`, `localai`, `chatgpt`, or `gemini`)"),
    })
}

fn resolve_chatgpt_overrides(base: &ChatGptConfig, p: &Value) -> (String, String, u8) {
    let model = p.get("model").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map_or_else(|| base.model.clone(), str::to_string);
    let quality = p
        .get("quality")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_lowercase())
        .filter(|s| chatgpt::QUALITIES.contains(&s.as_str()))
        .unwrap_or_else(|| base.quality.clone());
    let variations = p
        .get("variations")
        .and_then(Value::as_u64)
        .map(|n| (n as u8).clamp(chatgpt::MIN_VARIATIONS, chatgpt::MAX_VARIATIONS))
        .unwrap_or(base.variations);
    (model, quality, variations)
}

fn resolve_gemini_overrides(base: &GeminiConfig, p: &Value) -> (String, String, u8) {
    let model = p
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(|| base.model.clone(), |s| s.strip_prefix("models/").unwrap_or(s).to_string());
    let image_size = p
        .get("imageSize")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(|| base.image_size.clone(), str::to_string);
    let variations = p
        .get("variations")
        .and_then(Value::as_u64)
        .map(|n| (n as u8).clamp(chatgpt::MIN_VARIATIONS, chatgpt::MAX_VARIATIONS))
        .unwrap_or(base.variations);
    (model, image_size, variations)
}

fn resolve_local_overrides(base: &LocalAiConfig, p: &Value) -> (String, String, u32, f32, f32, u8) {
    let model = p.get("model").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map_or_else(|| base.model.clone(), str::to_string);
    let negative_prompt = p.get("negativePrompt").and_then(Value::as_str).map_or_else(|| base.negative_prompt.clone(), str::to_string);
    let steps = p.get("steps").and_then(Value::as_u64).map_or(base.steps, |v| (v as u32).clamp(1, 150));
    let cfg_scale = p.get("cfgScale").and_then(Value::as_f64).map_or(base.cfg_scale, |v| (v as f32).clamp(1.0, 30.0));
    let denoising = p.get("denoisingStrength").and_then(Value::as_f64).map_or(base.denoising_strength, |v| (v as f32).clamp(0.05, 1.0));
    let variations = p
        .get("variations")
        .and_then(Value::as_u64)
        .map(|n| (n as u8).clamp(chatgpt::MIN_VARIATIONS, chatgpt::MAX_VARIATIONS))
        .unwrap_or(base.variations);
    (model, negative_prompt, steps, cfg_scale, denoising, variations)
}

struct ApiInputs<'a> {
    width: u32,
    height: u32,
    image_rgba: &'a [u8],
    mask_rgba: &'a [u8],
    prompt: String,
    user_prompt: String,
    is_expand: bool,
}

fn build_backend(provider: AiProvider, p: &Value, input: ApiInputs<'_>) -> Result<PreparedBackend> {
    let image_png = chatgpt::encode_rgba_png(input.width, input.height, input.image_rgba).map_err(EngineError::Other)?;
    match provider {
        AiProvider::ChatGpt => {
            let cfg = chatgpt::config();
            if !cfg.is_logged_in() {
                return Err(EngineError::Other(
                    "ChatGPT AI plug-in is not signed in. Open Filter › Plug-ins › ChatGPT AI Settings… to enter your OpenAI API key.".into(),
                ));
            }
            let mask_png = chatgpt::encode_rgba_png(input.width, input.height, input.mask_rgba).map_err(EngineError::Other)?;
            let (model, quality, variations) = resolve_chatgpt_overrides(&cfg, p);
            let size = chatgpt::pick_api_size(input.width, input.height, &model).to_string();
            Ok(PreparedBackend::ChatGpt { config: cfg, request: EditRequest { image_png, mask_png, prompt: input.prompt, model, quality, variations, size } })
        }
        AiProvider::Gemini => {
            let cfg = gemini::config();
            if !cfg.is_logged_in() {
                return Err(EngineError::Other(
                    "Gemini AI plug-in is not signed in. Open Filter › Plug-ins › Gemini AI Settings… to enter your Google Gemini API key.".into(),
                ));
            }
            let mask_bw_png = gemini::encode_bw_mask_png(input.width, input.height, input.mask_rgba).map_err(EngineError::Other)?;
            let (model, image_size, variations) = resolve_gemini_overrides(&cfg, p);
            let aspect_ratio = gemini::pick_aspect_ratio(input.width, input.height).to_string();
            Ok(PreparedBackend::Gemini {
                config: cfg,
                request: GeminiEditRequest {
                    image_png,
                    mask_bw_png,
                    prompt: input.prompt,
                    model,
                    image_size,
                    aspect_ratio,
                    variations,
                    is_expand: input.is_expand,
                },
            })
        }
        AiProvider::LocalAi => {
            let cfg = local_ai::config();
            let mask_bw_png = gemini::encode_bw_mask_png(input.width, input.height, input.mask_rgba).map_err(EngineError::Other)?;
            let (model, negative_prompt, steps, cfg_scale, denoising_strength, variations) = resolve_local_overrides(&cfg, p);
            Ok(PreparedBackend::LocalAi {
                config: cfg,
                request: LocalAiEditRequest {
                    image_png,
                    mask_bw_png,
                    width: input.width,
                    height: input.height,
                    prompt: input.prompt,
                    negative_prompt,
                    model,
                    steps,
                    cfg_scale,
                    denoising_strength,
                    variations,
                    is_expand: input.is_expand,
                },
            })
        }
        AiProvider::WebBridge => {
            let cfg = web_bridge::config();
            let target = p.get("webTarget").and_then(Value::as_str).and_then(WebBridgeTarget::parse).unwrap_or(cfg.target);
            let mask_bw_png = gemini::encode_bw_mask_png(input.width, input.height, input.mask_rgba).map_err(EngineError::Other)?;
            let guide_rgba = web_bridge::build_guide_image(input.width, input.height, input.image_rgba, input.mask_rgba);
            let guide_png = chatgpt::encode_rgba_png(input.width, input.height, &guide_rgba).map_err(EngineError::Other)?;
            let web_prompt = web_bridge::build_web_prompt(&input.user_prompt, input.is_expand);
            Ok(PreparedBackend::WebBridge {
                target,
                guide_width: input.width,
                guide_height: input.height,
                guide_rgba,
                guide_png,
                original_png: image_png,
                mask_bw_png,
                web_prompt,
            })
        }
    }
}

fn context_rect_for_selection(sel: Rect, canvas: Rect) -> Rect {
    let pad_x = ((sel.width() / 3).max(64)) as i32;
    let pad_y = ((sel.height() / 3).max(64)) as i32;
    let x0 = sel.x0.saturating_sub(pad_x).max(canvas.x0);
    let y0 = sel.y0.saturating_sub(pad_y).max(canvas.y0);
    let x1 = sel.x1.saturating_add(pad_x).min(canvas.x1);
    let y1 = sel.y1.saturating_add(pad_y).min(canvas.y1);
    Rect::new(x0, y0, x1, y1)
}

fn f32_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn downscale_if_needed(width: u32, height: u32, rgba: Vec<u8>) -> (u32, u32, Vec<u8>) {
    let max_side = width.max(height);
    if max_side <= MAX_API_SIDE {
        return (width, height, rgba);
    }
    let scale = f64::from(MAX_API_SIDE) / f64::from(max_side);
    let dw = ((f64::from(width) * scale).round() as u32).max(1);
    let dh = ((f64::from(height) * scale).round() as u32).max(1);
    let src = chatgpt::DecodedImage { width, height, rgba };
    let resized = chatgpt::resize_rgba_bilinear(&src, dw, dh);
    (dw, dh, resized)
}

/// Prepares a Generative Fill job from the active document's selection.
pub fn prepare_generative_fill(s: &Session, p: &Value) -> Result<PreparedGenerativeJob> {
    let bad = |msg: String| EngineError::BadParams { cmd: GENERATIVE_FILL.into(), msg };
    let st = s.active().ok_or(EngineError::NoDocument)?;
    mode_supported(st.doc.mode).map_err(EngineError::Other)?;
    let sel_bounds = selection_bounds_on_canvas(&st.doc).ok_or_else(|| bad("make a selection first".into()))?;
    let sel = st.doc.selection.as_ref().ok_or_else(|| bad("make a selection first".into()))?;
    let provider = resolve_provider(GENERATIVE_FILL, p)?;

    let user_prompt = p.get("prompt").and_then(Value::as_str).unwrap_or("").trim().to_string();
    let api_prompt = if user_prompt.is_empty() { chatgpt::DEFAULT_FILL_PROMPT.to_string() } else { user_prompt.clone() };

    let ctx_rect = context_rect_for_selection(sel_bounds, st.doc.bounds());
    let cw = ctx_rect.width();
    let ch = ctx_rect.height();
    let flat = photocraft_compose::render(&st.doc, ctx_rect);
    let mut img_rgba = Vec::with_capacity((cw as usize) * (ch as usize) * 4);
    let mut mask_rgba = Vec::with_capacity((cw as usize) * (ch as usize) * 4);
    let mut mask_alpha = Vec::with_capacity((cw as usize) * (ch as usize));

    for y in ctx_rect.y0..ctx_rect.y1 {
        for x in ctx_rect.x0..ctx_rect.x1 {
            let idx = ((y - ctx_rect.y0) as usize) * (cw as usize) + ((x - ctx_rect.x0) as usize);
            let px = flat.px.get(idx).copied().unwrap_or([0.0; 4]);
            img_rgba.push(f32_to_u8(px[0]));
            img_rgba.push(f32_to_u8(px[1]));
            img_rgba.push(f32_to_u8(px[2]));
            img_rgba.push(f32_to_u8(px[3]));

            let s_val = sel.sample_channel(x, y, 0).clamp(0.0, 1.0);
            mask_alpha.push(s_val);
            // alpha = 0 marks regions to edit, alpha = 255 preserves pixels.
            let keep = if s_val > 0.02 { 0u8 } else { 255u8 };
            mask_rgba.extend_from_slice(&[0, 0, 0, keep]);
        }
    }

    let (api_w, api_h, api_img) = downscale_if_needed(cw, ch, img_rgba);
    let (_, _, api_mask) = downscale_if_needed(cw, ch, mask_rgba);
    let backend = build_backend(
        provider,
        p,
        ApiInputs { width: api_w, height: api_h, image_rgba: &api_img, mask_rgba: &api_mask, prompt: api_prompt, user_prompt: user_prompt.clone(), is_expand: false },
    )?;

    Ok(PreparedGenerativeJob {
        kind: GenerativeJobKind::Fill,
        doc_id: st.doc.id,
        layer_name: layer_title("Generative Fill", &user_prompt),
        prompt: user_prompt,
        target_rect: ctx_rect,
        mask_alpha,
        format: st.doc.pixel_format(),
        backend,
    })
}

/// Resolves crop/expand coordinates `(x, y, width, height)` in original document space from `p`.
fn resolve_expand_rect(doc: &Document, p: &Value) -> Result<(i32, i32, u32, u32)> {
    let bad = |msg: String| EngineError::BadParams { cmd: GENERATIVE_EXPAND.into(), msg };
    let doc_w = doc.size.width;
    let doc_h = doc.size.height;
    let has_box = p.get("width").is_some() || p.get("height").is_some() || p.get("x").is_some() || p.get("y").is_some();
    if has_box {
        let x = p.get("x").and_then(Value::as_f64).map_or(0, |v| v.round() as i32);
        let y = p.get("y").and_then(Value::as_f64).map_or(0, |v| v.round() as i32);
        let w = p.get("width").and_then(Value::as_f64).map(|v| v.round()).filter(|v| *v >= 1.0).ok_or_else(|| bad("`width` must be at least 1".into()))? as u32;
        let h =
            p.get("height").and_then(Value::as_f64).map(|v| v.round()).filter(|v| *v >= 1.0).ok_or_else(|| bad("`height` must be at least 1".into()))? as u32;
        return Ok((x, y, w, h));
    }
    let pad = |k: &str| p.get(k).and_then(Value::as_u64).unwrap_or(0) as u32;
    let (left, top, right, bottom) = (pad("left"), pad("top"), pad("right"), pad("bottom"));
    if left == 0 && top == 0 && right == 0 && bottom == 0 {
        return Err(bad("specify crop bounds (`x`, `y`, `width`, `height`) or padding (`left`, `top`, `right`, `bottom`)".into()));
    }
    let x = -(left as i32);
    let y = -(top as i32);
    let w = doc_w.saturating_add(left).saturating_add(right);
    let h = doc_h.saturating_add(top).saturating_add(bottom);
    Ok((x, y, w, h))
}

/// Computes the uncovered border mask inside the new `(new_w, new_h)` canvas where the original
/// canvas lands at `orig_rect` in new-canvas coordinates, with a smooth 4px feather along seams.
fn expand_masks(new_w: u32, new_h: u32, orig_rect: Rect) -> (Vec<u8>, Vec<f32>) {
    let count = (new_w as usize) * (new_h as usize);
    let mut mask_rgba = Vec::with_capacity(count * 4);
    let mut mask_alpha = Vec::with_capacity(count);
    let feather = 4i32;

    for y in 0..new_h as i32 {
        for x in 0..new_w as i32 {
            let inside = x >= orig_rect.x0 && x < orig_rect.x1 && y >= orig_rect.y0 && y < orig_rect.y1;
            if !inside {
                mask_rgba.extend_from_slice(&[0, 0, 0, 0]);
                mask_alpha.push(1.0);
                continue;
            }
            let mut min_dist = i32::MAX;
            if orig_rect.x0 > 0 {
                min_dist = min_dist.min(x - orig_rect.x0);
            }
            if orig_rect.x1 < new_w as i32 {
                min_dist = min_dist.min((orig_rect.x1 - 1) - x);
            }
            if orig_rect.y0 > 0 {
                min_dist = min_dist.min(y - orig_rect.y0);
            }
            if orig_rect.y1 < new_h as i32 {
                min_dist = min_dist.min((orig_rect.y1 - 1) - y);
            }
            if min_dist < feather {
                let t = 1.0 - (min_dist as f32 / feather as f32);
                let keep = if min_dist < 2 { 0u8 } else { 255u8 };
                mask_rgba.extend_from_slice(&[0, 0, 0, keep]);
                mask_alpha.push(t.clamp(0.0, 1.0));
            } else {
                mask_rgba.extend_from_slice(&[0, 0, 0, 255]);
                mask_alpha.push(0.0);
            }
        }
    }
    (mask_rgba, mask_alpha)
}

/// Prepares a Generative Expand job for cropping/expanding the canvas and outpainting the borders.
pub fn prepare_generative_expand(s: &Session, p: &Value) -> Result<PreparedGenerativeJob> {
    let bad = |msg: String| EngineError::BadParams { cmd: GENERATIVE_EXPAND.into(), msg };
    let st = s.active().ok_or(EngineError::NoDocument)?;
    mode_supported(st.doc.mode).map_err(EngineError::Other)?;
    let provider = resolve_provider(GENERATIVE_EXPAND, p)?;

    let (x, y, new_w, new_h) = resolve_expand_rect(&st.doc, p)?;
    let doc_w = st.doc.size.width as i32;
    let doc_h = st.doc.size.height as i32;
    let orig_in_new = Rect::new(-x, -y, doc_w - x, doc_h - y).intersect(&Rect::new(0, 0, new_w as i32, new_h as i32));
    if orig_in_new.width() == new_w && orig_in_new.height() == new_h {
        return Err(bad("expand the crop frame beyond the current canvas edges to use Generative Expand".into()));
    }

    let user_prompt = p.get("prompt").and_then(Value::as_str).unwrap_or("").trim().to_string();
    let api_prompt = if user_prompt.is_empty() { chatgpt::DEFAULT_EXPAND_PROMPT.to_string() } else { user_prompt.clone() };

    let flat = photocraft_compose::flatten(&st.doc);
    let mut img_rgba = vec![0u8; (new_w as usize) * (new_h as usize) * 4];
    for ny in orig_in_new.y0..orig_in_new.y1 {
        let oy = ny + y;
        for nx in orig_in_new.x0..orig_in_new.x1 {
            let ox = nx + x;
            let src_idx = (oy as usize) * (st.doc.size.width as usize) + (ox as usize);
            let dst_idx = ((ny as usize) * (new_w as usize) + (nx as usize)) * 4;
            if let Some(px) = flat.px.get(src_idx) {
                img_rgba[dst_idx] = f32_to_u8(px[0]);
                img_rgba[dst_idx + 1] = f32_to_u8(px[1]);
                img_rgba[dst_idx + 2] = f32_to_u8(px[2]);
                img_rgba[dst_idx + 3] = f32_to_u8(px[3]);
            }
        }
    }

    let (mask_rgba, mask_alpha) = expand_masks(new_w, new_h, orig_in_new);
    let (api_w, api_h, api_img) = downscale_if_needed(new_w, new_h, img_rgba);
    let (_, _, api_mask) = downscale_if_needed(new_w, new_h, mask_rgba);
    let backend = build_backend(
        provider,
        p,
        ApiInputs { width: api_w, height: api_h, image_rgba: &api_img, mask_rgba: &api_mask, prompt: api_prompt, user_prompt: user_prompt.clone(), is_expand: true },
    )?;

    let delete_cropped = p.get("deleteCroppedPixels").and_then(Value::as_bool).unwrap_or(false);
    let crop_params = json!({
        "x": x,
        "y": y,
        "width": new_w,
        "height": new_h,
        "deleteCroppedPixels": delete_cropped,
    });

    Ok(PreparedGenerativeJob {
        kind: GenerativeJobKind::Expand { crop_params },
        doc_id: st.doc.id,
        layer_name: layer_title("Generative Expand", &user_prompt),
        prompt: user_prompt,
        target_rect: Rect::new(0, 0, new_w as i32, new_h as i32),
        mask_alpha,
        format: st.doc.pixel_format(),
        backend,
    })
}

/// Converts a single decoded generated image into an aligned, mask-feathered PhotoCraft [`Surface`]
/// ready to land with [`apply_generative_result`]. Used by automated providers and Web Bridge.
pub fn build_surface_from_decoded(job: &PreparedGenerativeJob, decoded: &chatgpt::DecodedImage) -> Surface {
    chatgpt::build_variation_surface(decoded, job.target_rect, &job.mask_alpha, job.format)
}

/// Runs the prepared OpenAI, Gemini, or Local AI image edit call and builds ready-to-land
/// PhotoCraft [`Surface`]s. Safe to execute on a background worker thread.
pub fn run_prepared_job(job: &PreparedGenerativeJob) -> std::result::Result<Vec<Surface>, String> {
    let decoded = match &job.backend {
        PreparedBackend::ChatGpt { config, request } => chatgpt::edit_images(config, request)?,
        PreparedBackend::Gemini { config, request } => gemini::edit_images(config, request)?,
        PreparedBackend::LocalAi { config, request } => local_ai::edit_images(config, request)?,
        PreparedBackend::WebBridge { .. } => {
            return Err("Web Bridge runs interactively via your browser — paste or import the generated image back into PhotoCraft.".into());
        }
    };
    let surfaces = decoded.iter().map(|img| build_surface_from_decoded(job, img)).collect();
    Ok(surfaces)
}

/// Lands generated variations onto the document as a new Generative Layer (running the expand crop
/// first when `job.kind` is [`GenerativeJobKind::Expand`]).
pub fn apply_generative_result(s: &mut Session, job: &PreparedGenerativeJob, variations: Vec<Surface>) -> Result<Value> {
    if variations.is_empty() {
        return Err(EngineError::Other(format!("{} returned no generated variations", job.provider().label())));
    }
    if let GenerativeJobKind::Expand { crop_params } = &job.kind {
        s.execute("image.crop", crop_params.clone())?;
    }
    let history_label = match job.kind {
        GenerativeJobKind::Fill => "Generative Fill",
        GenerativeJobKind::Expand { .. } => "Generative Expand",
    };
    let count = variations.len();
    let layer_id = s.edit(history_label, |doc, active| {
        let mut layer = Layer::raster(job.layer_name.clone(), doc.pixel_format());
        if let Some(surf) = layer.surface_mut() {
            *surf = variations[0].clone();
        }
        layer.generative = Some(Arc::new(Generative::new(job.prompt.clone(), variations)));
        let place = crate::layer_place::new_plain_layer(doc, *active, false, false);
        let id = crate::layer_place::insert_new(doc, *active, layer, place);
        if matches!(job.kind, GenerativeJobKind::Fill) {
            doc.selection = None;
        }
        *active = Some(id);
        Ok(id)
    })?;
    Ok(json!({
        "layer": layer_id.0,
        "variations": count,
        "prompt": job.prompt,
        "model": job.model(),
        "provider": job.provider().id(),
    }))
}

fn run_generative_fill(s: &mut Session, p: &Value) -> Result<Value> {
    let job = prepare_generative_fill(s, p)?;
    let variations = run_prepared_job(&job).map_err(EngineError::Other)?;
    apply_generative_result(s, &job, variations)
}

fn run_generative_expand(s: &mut Session, p: &Value) -> Result<Value> {
    let job = prepare_generative_expand(s, p)?;
    let variations = run_prepared_job(&job).map_err(EngineError::Other)?;
    apply_generative_result(s, &job, variations)
}

fn run_chatgpt_settings(_s: &mut Session, p: &Value) -> Result<Value> {
    let persist = p.get("persist").and_then(Value::as_bool).unwrap_or(true);
    let mut cfg = chatgpt::config();
    let mut changed = false;

    if p.get("logout").and_then(Value::as_bool) == Some(true) {
        cfg = chatgpt::logout(persist).map_err(EngineError::Other)?;
        return Ok(cfg.public_json());
    }
    if let Some(key) = p.get("apiKey").and_then(Value::as_str) {
        cfg.api_key = key.to_string();
        changed = true;
    }
    if let Some(url) = p.get("baseUrl").and_then(Value::as_str) {
        cfg.base_url = url.to_string();
        changed = true;
    }
    if let Some(model) = p.get("model").and_then(Value::as_str) {
        cfg.model = model.to_string();
        changed = true;
    }
    if let Some(quality) = p.get("quality").and_then(Value::as_str) {
        cfg.quality = quality.to_string();
        changed = true;
    }
    if let Some(n) = p.get("variations").and_then(Value::as_u64) {
        cfg.variations = (n as u8).clamp(chatgpt::MIN_VARIATIONS, chatgpt::MAX_VARIATIONS);
        changed = true;
    }
    if let Some(org) = p.get("organization").and_then(Value::as_str) {
        cfg.organization = org.to_string();
        changed = true;
    }
    if changed {
        cfg = chatgpt::set_config(cfg, persist).map_err(EngineError::Other)?;
    }

    let mut reply = cfg.public_json();
    if p.get("test").and_then(Value::as_bool) == Some(true) {
        let status = chatgpt::test_connection(&cfg).map_err(EngineError::Other)?;
        if let Some(obj) = reply.as_object_mut() {
            obj.insert("connection".into(), serde_json::to_value(status).unwrap_or(Value::Null));
        }
    }
    Ok(reply)
}

fn run_gemini_settings(_s: &mut Session, p: &Value) -> Result<Value> {
    let persist = p.get("persist").and_then(Value::as_bool).unwrap_or(true);
    let mut cfg = gemini::config();
    let mut changed = false;

    if p.get("logout").and_then(Value::as_bool) == Some(true) {
        cfg = gemini::logout(persist).map_err(EngineError::Other)?;
        return Ok(cfg.public_json());
    }
    if let Some(key) = p.get("apiKey").and_then(Value::as_str) {
        cfg.api_key = key.to_string();
        changed = true;
    }
    if let Some(url) = p.get("baseUrl").and_then(Value::as_str) {
        cfg.base_url = url.to_string();
        changed = true;
    }
    if let Some(model) = p.get("model").and_then(Value::as_str) {
        cfg.model = model.to_string();
        changed = true;
    }
    if let Some(size) = p.get("imageSize").and_then(Value::as_str) {
        cfg.image_size = size.to_string();
        changed = true;
    }
    if let Some(n) = p.get("variations").and_then(Value::as_u64) {
        cfg.variations = (n as u8).clamp(chatgpt::MIN_VARIATIONS, chatgpt::MAX_VARIATIONS);
        changed = true;
    }
    if changed {
        cfg = gemini::set_config(cfg, persist).map_err(EngineError::Other)?;
    }

    let mut reply = cfg.public_json();
    if p.get("test").and_then(Value::as_bool) == Some(true) {
        let status = gemini::test_connection(&cfg).map_err(EngineError::Other)?;
        if let Some(obj) = reply.as_object_mut() {
            obj.insert("connection".into(), serde_json::to_value(status).unwrap_or(Value::Null));
        }
    }
    Ok(reply)
}

fn run_local_ai_settings(_s: &mut Session, p: &Value) -> Result<Value> {
    let persist = p.get("persist").and_then(Value::as_bool).unwrap_or(true);
    let mut cfg = local_ai::config();
    let mut changed = false;

    if let Some(raw) = p.get("backend").and_then(Value::as_str)
        && let Some(backend) = LocalAiBackend::parse(raw)
    {
        cfg.backend = backend;
        changed = true;
    }
    if let Some(url) = p.get("baseUrl").and_then(Value::as_str) {
        cfg.base_url = url.to_string();
        changed = true;
    }
    if let Some(model) = p.get("model").and_then(Value::as_str) {
        cfg.model = model.to_string();
        changed = true;
    }
    if let Some(neg) = p.get("negativePrompt").and_then(Value::as_str) {
        cfg.negative_prompt = neg.to_string();
        changed = true;
    }
    if let Some(steps) = p.get("steps").and_then(Value::as_u64) {
        cfg.steps = (steps as u32).clamp(1, 150);
        changed = true;
    }
    if let Some(scale) = p.get("cfgScale").and_then(Value::as_f64) {
        cfg.cfg_scale = (scale as f32).clamp(1.0, 30.0);
        changed = true;
    }
    if let Some(denoise) = p.get("denoisingStrength").and_then(Value::as_f64) {
        cfg.denoising_strength = (denoise as f32).clamp(0.05, 1.0);
        changed = true;
    }
    if let Some(n) = p.get("variations").and_then(Value::as_u64) {
        cfg.variations = (n as u8).clamp(chatgpt::MIN_VARIATIONS, chatgpt::MAX_VARIATIONS);
        changed = true;
    }
    if changed {
        cfg = local_ai::set_config(cfg, persist).map_err(EngineError::Other)?;
    }

    let mut reply = cfg.public_json();
    if p.get("test").and_then(Value::as_bool) == Some(true) {
        let status = local_ai::test_connection(&cfg).map_err(EngineError::Other)?;
        if let Some(obj) = reply.as_object_mut() {
            obj.insert("connection".into(), serde_json::to_value(status).unwrap_or(Value::Null));
        }
    }
    Ok(reply)
}

fn run_web_bridge_settings(_s: &mut Session, p: &Value) -> Result<Value> {
    let persist = p.get("persist").and_then(Value::as_bool).unwrap_or(true);
    let mut cfg = web_bridge::config();
    let mut changed = false;

    if let Some(raw) = p.get("target").and_then(Value::as_str)
        && let Some(target) = WebBridgeTarget::parse(raw)
    {
        cfg.target = target;
        changed = true;
    }
    if let Some(url) = p.get("customUrl").and_then(Value::as_str) {
        cfg.custom_url = url.to_string();
        changed = true;
    }
    if let Some(v) = p.get("autoOpenBrowser").and_then(Value::as_bool) {
        cfg.auto_open_browser = v;
        changed = true;
    }
    if let Some(v) = p.get("autoCopyImage").and_then(Value::as_bool) {
        cfg.auto_copy_image = v;
        changed = true;
    }
    if changed {
        cfg = web_bridge::set_config(cfg, persist).map_err(EngineError::Other)?;
    }
    Ok(cfg.public_json())
}

fn select_variation(s: &mut Session, p: &Value) -> Result<Value> {
    let bad = |msg: String| EngineError::BadParams { cmd: SELECT_VARIATION.into(), msg };
    let layer = generative_target(s, p)?.ok_or_else(|| bad("select a generative layer first".into()))?;
    let index = p.get("index").and_then(Value::as_u64).ok_or_else(|| bad("`index` must be a variation number from 0".into()))?;
    let index = usize::try_from(index).unwrap_or(usize::MAX);
    let count = s.active().and_then(|st| st.doc.layer(layer)).and_then(|l| l.generative.as_ref()).map_or(0, |g| g.variations.len());
    if index >= count {
        return Err(bad(format!("this generative layer has {count} variations")));
    }
    check_unlocked(s, layer)?;
    let gone = || EngineError::Other("the generative layer is gone".into());
    s.edit("Generative Variation", |doc, _| {
        let l = doc.layer_mut(layer).ok_or(EngineError::NoLayer(layer))?;
        let g = std::sync::Arc::make_mut(l.generative.as_mut().ok_or_else(gone)?);
        g.selected = index;
        // The variations are kept transformed with the layer, so the copy needs no placing.
        let shown = g.variations.get(index).cloned().ok_or_else(gone)?;
        *l.surface_mut().ok_or_else(|| EngineError::Other("the generative layer has no pixels".into()))? = shown;
        Ok(())
    })?;
    Ok(json!({"layer": layer.0, "index": index}))
}

/// The generative layer and built-in Web Bridge / Local AI / ChatGPT / Google Gemini commands.
pub fn specs() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            id: GENERATIVE_FILL,
            label: "AI Fill…",
            menu: &["Edit"],
            shortcut: None,
            params: r#"{"prompt":str?,"provider":"webbridge"|"localai"|"chatgpt"|"gemini"?,"variations":1..4?,"model":str?,"quality":str?,"imageSize":str?,"webTarget":"chatgpt"|"gemini"|"custom"?} fills the active selection and adds a generative layer."#,
            enabled: fill_enabled,
            run: run_generative_fill,
            journal: true,
        },
        CommandSpec {
            id: GENERATIVE_EXPAND,
            label: "Generative Expand…",
            menu: &["Edit"],
            shortcut: None,
            params: r#"{"x":int?,"y":int?,"width":uint?,"height":uint?,"left":uint?,"top":uint?,"right":uint?,"bottom":uint?,"prompt":str?,"provider":"webbridge"|"localai"|"chatgpt"|"gemini"?,"variations":1..4?,"model":str?,"quality":str?,"imageSize":str?,"webTarget":"chatgpt"|"gemini"|"custom"?,"deleteCroppedPixels":bool?} expands the canvas and fills the new borders."#,
            enabled: expand_enabled,
            run: run_generative_expand,
            journal: true,
        },
        CommandSpec {
            id: SELECT_VARIATION,
            label: "Generative Variation",
            menu: &[],
            shortcut: None,
            params: r#"{"index":uint,"layer":id?} makes the active generative layer (or `layer`) show variation `index` (0 = the first)."#,
            enabled: select_enabled,
            run: select_variation,
            journal: true,
        },
        CommandSpec {
            id: WEB_BRIDGE_SETTINGS,
            label: "Web Bridge (ChatGPT Go / Gemini Pro)…",
            menu: &["Filter", "Plug-ins"],
            shortcut: None,
            params: r#"{"target":"chatgpt"|"gemini"|"custom"?,"customUrl":str?,"autoOpenBrowser":bool?,"autoCopyImage":bool?,"persist":bool?} configures the zero-API-cost Web Bridge plug-in."#,
            enabled: always_enabled,
            run: run_web_bridge_settings,
            journal: false,
        },
        CommandSpec {
            id: LOCAL_AI_SETTINGS,
            label: "Local AI Settings (ComfyUI / A1111)…",
            menu: &["Filter", "Plug-ins"],
            shortcut: None,
            params: r#"{"backend":"a1111"|"comfyui"?,"baseUrl":str?,"model":str?,"negativePrompt":str?,"steps":uint?,"cfgScale":num?,"denoisingStrength":num?,"variations":1..4?,"test":bool?,"persist":bool?} configures the free Local AI plug-in."#,
            enabled: always_enabled,
            run: run_local_ai_settings,
            journal: false,
        },
        CommandSpec {
            id: CHATGPT_SETTINGS,
            label: "ChatGPT AI Settings…",
            menu: &["Filter", "Plug-ins"],
            shortcut: None,
            params: r#"{"apiKey":str?,"baseUrl":str?,"model":str?,"quality":str?,"variations":1..4?,"organization":str?,"logout":bool?,"test":bool?,"persist":bool?} configures the built-in ChatGPT / OpenAI image plug-in."#,
            enabled: always_enabled,
            run: run_chatgpt_settings,
            journal: false,
        },
        CommandSpec {
            id: GEMINI_SETTINGS,
            label: "Gemini AI Settings…",
            menu: &["Filter", "Plug-ins"],
            shortcut: None,
            params: r#"{"apiKey":str?,"baseUrl":str?,"model":str?,"imageSize":str?,"variations":1..4?,"logout":bool?,"test":bool?,"persist":bool?} configures the built-in Google Gemini image plug-in."#,
            enabled: always_enabled,
            run: run_gemini_settings,
            journal: false,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;
    use std::io::{Read as _, Write as _};
    use std::net::TcpListener;

    static CFG_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn solid_png(w: u32, h: u32, rgba: [u8; 4]) -> Vec<u8> {
        let mut buf = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            buf.extend_from_slice(&rgba);
        }
        chatgpt::encode_rgba_png(w, h, &buf).unwrap()
    }

    fn spawn_http_mock(responses: Vec<String>, suffix: &'static str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for body in responses {
                let (mut stream, _) = listener.accept().unwrap();
                stream.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
                let mut req_buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut content_length: Option<usize> = None;
                let mut header_end: Option<usize> = None;
                loop {
                    let n = stream.read(&mut tmp).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    req_buf.extend_from_slice(&tmp[..n]);
                    if header_end.is_none()
                        && let Some(pos) = req_buf.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        header_end = Some(pos + 4);
                        let headers = String::from_utf8_lossy(&req_buf[..pos]);
                        for line in headers.lines() {
                            if let Some((k, v)) = line.split_once(':')
                                && k.trim().eq_ignore_ascii_case("content-length")
                            {
                                content_length = v.trim().parse::<usize>().ok();
                            }
                        }
                    }
                    if let Some(end) = header_end
                        && req_buf.len() >= end + content_length.unwrap_or(0)
                    {
                        break;
                    }
                }
                let response = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                let _ = stream.write_all(response.as_bytes());
            }
        });
        format!("http://{addr}/{suffix}")
    }

    fn spawn_openai_edit_mock(colors: &[[u8; 4]]) -> String {
        let b64 = base64::engine::general_purpose::STANDARD;
        let data: Vec<Value> = colors.iter().map(|c| json!({"b64_json": b64.encode(solid_png(16, 16, *c))})).collect();
        spawn_http_mock(vec![json!({"data": data}).to_string()], "v1")
    }

    fn spawn_gemini_edit_mock(colors: &[[u8; 4]]) -> String {
        let b64 = base64::engine::general_purpose::STANDARD;
        let responses: Vec<String> = colors
            .iter()
            .map(|c| {
                json!({
                    "candidates": [{
                        "content": {
                            "parts": [{"inlineData": {"mimeType": "image/png", "data": b64.encode(solid_png(16, 16, *c))}}]
                        }
                    }]
                })
                .to_string()
            })
            .collect();
        spawn_http_mock(responses, "v1beta")
    }

    #[test]
    fn generative_fill_creates_generative_layer_with_variations() {
        let _guard = CFG_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev = chatgpt::config();
        let base_url = spawn_openai_edit_mock(&[[255, 0, 0, 255], [0, 255, 0, 255]]);
        chatgpt::set_config(ChatGptConfig { api_key: "sk-test-fill-1234".into(), base_url, variations: 2, ..ChatGptConfig::default() }, false).unwrap();

        let mut s = crate::session();
        s.execute("file.new", json!({"width": 32, "height": 32, "background": "#ffffff"})).unwrap();
        assert!(fill_enabled(&s).is_err(), "no selection yet");
        s.execute("select.rect", json!({"x": 8, "y": 8, "width": 16, "height": 16})).unwrap();
        assert!(fill_enabled(&s).is_ok());

        let r = s.execute(GENERATIVE_FILL, json!({"provider": "chatgpt", "prompt": "red cube", "variations": 2})).unwrap();
        assert_eq!(r["variations"], 2);
        assert_eq!(r["provider"], "chatgpt");
        let layer_id = LayerId(r["layer"].as_u64().unwrap());
        let doc = &s.active().unwrap().doc;
        assert!(doc.selection.is_none(), "selection cleared after landing generative fill");
        let layer = doc.layer(layer_id).unwrap();
        assert_eq!(layer.name, "Generative Fill: red cube");
        let g = layer.generative.as_ref().expect("generative layer data attached");
        assert_eq!(g.prompt, "red cube");
        assert_eq!(g.variations.len(), 2);
        assert!(layer.surface().unwrap().rgba(16, 16)[0] > 0.9);
        assert!(layer.surface().unwrap().rgba(1, 1)[3] < 0.01);

        s.execute(SELECT_VARIATION, json!({"index": 1})).unwrap();
        let shown = s.active().unwrap().doc.layer(layer_id).unwrap().surface().unwrap();
        assert!(shown.rgba(16, 16)[1] > 0.9);

        let _ = chatgpt::set_config(prev, false);
    }

    #[test]
    fn generative_expand_enlarges_canvas_and_fills_borders() {
        let _guard = CFG_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev = chatgpt::config();
        let base_url = spawn_openai_edit_mock(&[[0, 0, 255, 255]]);
        chatgpt::set_config(ChatGptConfig { api_key: "sk-test-expand-1234".into(), base_url, variations: 1, ..ChatGptConfig::default() }, false).unwrap();

        let mut s = crate::session();
        s.execute("file.new", json!({"width": 20, "height": 20, "background": "#ff0000"})).unwrap();
        let r = s.execute(GENERATIVE_EXPAND, json!({"provider": "chatgpt", "left": 10, "right": 10, "top": 5, "bottom": 5, "prompt": "blue sky"})).unwrap();
        assert_eq!(r["variations"], 1);
        let st = s.active().unwrap();
        assert_eq!((st.doc.size.width, st.doc.size.height), (40, 30));
        let layer_id = LayerId(r["layer"].as_u64().unwrap());
        let layer = st.doc.layer(layer_id).unwrap();
        assert!(layer.generative.is_some());
        assert!(layer.surface().unwrap().rgba(2, 15)[2] > 0.9);
        assert!(layer.surface().unwrap().rgba(20, 15)[3] < 0.01);

        let _ = chatgpt::set_config(prev, false);
    }

    #[test]
    fn gemini_provider_supports_fill_and_expand() {
        let _guard = CFG_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev = gemini::config();
        let fill_url = spawn_gemini_edit_mock(&[[0, 255, 0, 255], [255, 255, 0, 255]]);
        gemini::set_config(GeminiConfig { api_key: "AIzaTestGemini12345".into(), base_url: fill_url, variations: 2, ..GeminiConfig::default() }, false).unwrap();

        let mut s = crate::session();
        s.execute("file.new", json!({"width": 32, "height": 32, "background": "#ffffff"})).unwrap();
        s.execute("select.rect", json!({"x": 8, "y": 8, "width": 16, "height": 16})).unwrap();
        let r = s.execute(GENERATIVE_FILL, json!({"provider": "gemini", "prompt": "green forest", "variations": 2})).unwrap();
        assert_eq!(r["provider"], "gemini");
        assert_eq!(r["variations"], 2);
        let layer_id = LayerId(r["layer"].as_u64().unwrap());
        assert!(s.active().unwrap().doc.layer(layer_id).unwrap().surface().unwrap().rgba(16, 16)[1] > 0.9);

        let expand_url = spawn_gemini_edit_mock(&[[255, 0, 255, 255]]);
        gemini::set_config(GeminiConfig { api_key: "AIzaTestGemini12345".into(), base_url: expand_url, variations: 1, ..GeminiConfig::default() }, false).unwrap();
        let r = s.execute(GENERATIVE_EXPAND, json!({"provider": "gemini", "left": 8, "right": 8, "prompt": "magenta sunset"})).unwrap();
        assert_eq!(r["provider"], "gemini");
        assert_eq!(s.active().unwrap().doc.size.width, 48);
        let expand_id = LayerId(r["layer"].as_u64().unwrap());
        assert!(s.active().unwrap().doc.layer(expand_id).unwrap().surface().unwrap().rgba(2, 16)[0] > 0.9);

        let _ = gemini::set_config(prev, false);
    }

    #[test]
    fn local_ai_and_web_bridge_workflows() {
        let _guard = CFG_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev = local_ai::config();
        let b64 = base64::engine::general_purpose::STANDARD;
        let a1111_body = json!({"images": [b64.encode(solid_png(16, 16, [20, 180, 220, 255]))]}).to_string();
        let base_url = spawn_http_mock(vec![a1111_body], "");
        let base_url = base_url.trim_end_matches('/').to_string();
        local_ai::set_config(LocalAiConfig { backend: LocalAiBackend::A1111, base_url, variations: 1, ..LocalAiConfig::default() }, false).unwrap();

        let mut s = crate::session();
        s.execute("file.new", json!({"width": 32, "height": 32, "background": "#ffffff"})).unwrap();
        s.execute("select.rect", json!({"x": 8, "y": 8, "width": 16, "height": 16})).unwrap();
        let r = s.execute(GENERATIVE_FILL, json!({"provider": "localai", "prompt": "cyan crystal", "variations": 1})).unwrap();
        assert_eq!(r["provider"], "localai");
        let layer_id = LayerId(r["layer"].as_u64().unwrap());
        assert!(s.active().unwrap().doc.layer(layer_id).unwrap().surface().unwrap().rgba(16, 16)[2] > 0.8);

        // Web Bridge preparation + landing a pasted/imported image as a masked Generative Layer.
        s.execute("select.rect", json!({"x": 4, "y": 4, "width": 12, "height": 12})).unwrap();
        let job = prepare_generative_fill(&s, &json!({"provider": "webbridge", "webTarget": "gemini", "prompt": "orange star"})).unwrap();
        assert_eq!(job.provider(), AiProvider::WebBridge);
        let decoded = chatgpt::decode_api_image(&solid_png(32, 32, [255, 128, 0, 255])).unwrap();
        let surf = build_surface_from_decoded(&job, &decoded);
        let applied = apply_generative_result(&mut s, &job, vec![surf]).unwrap();
        assert_eq!(applied["provider"], "webbridge");
        let web_layer = LayerId(applied["layer"].as_u64().unwrap());
        let shown = s.active().unwrap().doc.layer(web_layer).unwrap().surface().unwrap();
        assert!(shown.rgba(10, 10)[0] > 0.9, "masked region filled");
        assert!(shown.rgba(28, 28)[3] < 0.01, "unmasked pixels preserved");

        let _ = local_ai::set_config(prev, false);
    }
}
