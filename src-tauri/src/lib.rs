use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tauri::{AppHandle, Emitter, State};

use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::whisper::{self as candle_whisper, Config as WhisperConfig};
use tokenizers::Tokenizer;
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

const WHISPER_SAMPLE_RATE: usize = 16_000;

enum LoadedEngine {
    /// GGML (.bin) or GGUF (.gguf) via whisper.cpp
    WhisperCpp {
        ctx: WhisperContext,
        format_label: String,
    },
    /// Hugging Face model.safetensors + config.json + tokenizer.json via Candle
    CandleSafetensors {
        model: candle_whisper::model::Whisper,
        tokenizer: Tokenizer,
        config: WhisperConfig,
        mel_filters: Vec<f32>,
        device: Device,
    },
    /// Apple MLX Whisper folder (weights.npz or MLX model.safetensors + config.json)
    MlxWhisper {
        model_dir: String,
        python_bin: String,
    },
}

struct AppState {
    engine: Arc<Mutex<Option<LoadedEngine>>>,
    is_listening: Arc<AtomicBool>,
}

#[derive(Clone, Serialize)]
struct TranscriptEvent {
    text: String,
}

#[derive(Clone, Serialize)]
struct StatusEvent {
    message: String,
}

#[derive(Clone, Serialize)]
struct FolderScanResult {
    detected_backend: String, // "gguf_ggml" | "safetensors" | "mlx" | "unknown"
    checkpoint_files: Vec<String>,
    summary: String,
}

#[derive(Clone, Serialize)]
struct LoadModelResponse {
    model_name: String,
    backend_used: String,
}

#[derive(Deserialize)]
struct HfWhisperConfig {
    vocab_size: usize,
    num_mel_bins: usize,
    encoder_layers: usize,
    encoder_attention_heads: usize,
    decoder_layers: usize,
    decoder_attention_heads: usize,
    d_model: usize,
    max_source_positions: usize,
    max_target_positions: usize,
    #[serde(default)]
    suppress_tokens: Vec<u32>,
}

fn emit_status(app: &AppHandle, msg: impl Into<String>) {
    let _ = app.emit(
        "whisper://status",
        StatusEvent {
            message: msg.into(),
        },
    );
}

fn best_candle_device() -> Device {
    #[cfg(feature = "metal")]
    {
        if let Ok(dev) = Device::new_metal(0) {
            return dev;
        }
    }
    Device::Cpu
}

fn resample_to_16k_mono(input: &[f32], channels: usize, in_rate: u32) -> Vec<f32> {
    if input.is_empty() || channels == 0 {
        return Vec::new();
    }
    let mono: Vec<f32> = input
        .chunks(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect();

    if in_rate as usize == WHISPER_SAMPLE_RATE {
        return mono;
    }

    let ratio = in_rate as f64 / WHISPER_SAMPLE_RATE as f64;
    let out_len = ((mono.len() as f64) / ratio).floor() as usize;
    let mut out = Vec::with_capacity(out_len);

    for i in 0..out_len {
        let src_pos = i as f64 * ratio;
        let idx = src_pos.floor() as usize;
        let frac = (src_pos - idx as f64) as f32;
        let s0 = mono[idx];
        let s1 = *mono.get(idx + 1).unwrap_or(&s0);
        out.push(s0 + (s1 - s0) * frac);
    }
    out
}

fn scan_directory(path: &Path) -> Result<FolderScanResult, String> {
    if !path.is_dir() {
        return Err(format!("Folder does not exist: {}", path.display()));
    }

    let mut gguf_or_bin = Vec::new();
    let mut safetensors = Vec::new();
    let mut has_weights_npz = false;
    let mut has_config_json = false;
    let mut has_tokenizer_json = false;

    let entries = fs::read_dir(path).map_err(|e| format!("Failed to read folder: {}", e))?;
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let fname = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string();
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");

        if ext.eq_ignore_ascii_case("gguf") || ext.eq_ignore_ascii_case("bin") {
            gguf_or_bin.push(fname.clone());
        } else if ext.eq_ignore_ascii_case("safetensors") {
            safetensors.push(fname.clone());
        } else if fname == "weights.npz" {
            has_weights_npz = true;
        } else if fname == "config.json" {
            has_config_json = true;
        } else if fname == "tokenizer.json" {
            has_tokenizer_json = true;
        }
    }

    gguf_or_bin.sort();
    safetensors.sort();

    // 1. MLX format: weights.npz + config.json, OR safetensors + config.json without tokenizer.json
    if has_weights_npz && has_config_json {
        return Ok(FolderScanResult {
            detected_backend: "mlx".to_string(),
            checkpoint_files: vec!["weights.npz".to_string()],
            summary: "Detected MLX Whisper model (weights.npz + config.json)".to_string(),
        });
    }

    // 2. Hugging Face Safetensors format: *.safetensors + config.json + tokenizer.json
    if !safetensors.is_empty() && has_config_json && has_tokenizer_json {
        return Ok(FolderScanResult {
            detected_backend: "safetensors".to_string(),
            checkpoint_files: safetensors,
            summary: "Detected Hugging Face Safetensors Whisper model".to_string(),
        });
    }

    // 3. MLX quantized safetensors (has model.safetensors + config.json, no tokenizer.json)
    if !safetensors.is_empty() && has_config_json && !has_tokenizer_json {
        return Ok(FolderScanResult {
            detected_backend: "mlx".to_string(),
            checkpoint_files: safetensors,
            summary: "Detected MLX Safetensors Whisper folder (config.json without tokenizer.json)"
                .to_string(),
        });
    }

    // 4. GGUF or GGML .bin
    if !gguf_or_bin.is_empty() {
        return Ok(FolderScanResult {
            detected_backend: "gguf_ggml".to_string(),
            checkpoint_files: gguf_or_bin,
            summary: "Detected GGUF / GGML Whisper checkpoint".to_string(),
        });
    }

    // 5. Partial Safetensors folder missing config.json or tokenizer.json
    if !safetensors.is_empty() {
        return Ok(FolderScanResult {
            detected_backend: "safetensors".to_string(),
            checkpoint_files: safetensors,
            summary: "Found .safetensors (ensure config.json and tokenizer.json are in the folder)"
                .to_string(),
        });
    }

    Ok(FolderScanResult {
        detected_backend: "unknown".to_string(),
        checkpoint_files: Vec::new(),
        summary: "No .gguf, .bin, .safetensors, or MLX weights.npz found in folder.".to_string(),
    })
}

#[tauri::command]
fn inspect_model_folder(folder_path: String) -> Result<FolderScanResult, String> {
    scan_directory(Path::new(&folder_path))
}

fn load_candle_safetensors_engine(
    folder: &Path,
    safetensors_file: &str,
) -> Result<LoadedEngine, String> {
    let config_path = folder.join("config.json");
    let tokenizer_path = folder.join("tokenizer.json");
    let weights_path = folder.join(safetensors_file);

    if !config_path.is_file() {
        return Err("Missing config.json in Safetensors model folder.".to_string());
    }
    if !tokenizer_path.is_file() {
        return Err(
            "Missing tokenizer.json in Safetensors model folder (required for Candle Safetensors)."
                .to_string(),
        );
    }
    if !weights_path.is_file() {
        return Err(format!("Weights file not found: {}", weights_path.display()));
    }

    let cfg_bytes = fs::read(&config_path).map_err(|e| format!("Read config.json error: {}", e))?;
    let hf_cfg: HfWhisperConfig =
        serde_json::from_slice(&cfg_bytes).map_err(|e| format!("Parse config.json error: {}", e))?;

    let config = WhisperConfig {
        num_mel_bins: hf_cfg.num_mel_bins,
        max_source_positions: hf_cfg.max_source_positions,
        d_model: hf_cfg.d_model,
        encoder_attention_heads: hf_cfg.encoder_attention_heads,
        encoder_layers: hf_cfg.encoder_layers,
        vocab_size: hf_cfg.vocab_size,
        max_target_positions: hf_cfg.max_target_positions,
        decoder_attention_heads: hf_cfg.decoder_attention_heads,
        decoder_layers: hf_cfg.decoder_layers,
        suppress_tokens: hf_cfg.suppress_tokens,
    };

    let tokenizer = Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| format!("Failed to load tokenizer.json: {}", e))?;

    let device = best_candle_device();
    let vb = unsafe {
        VarBuilder::from_mmaped_safetensors(&[weights_path], DType::F32, &device)
            .map_err(|e| format!("Failed to memory-map safetensors: {}", e))?
    };

    let model = candle_whisper::model::Whisper::load(&vb, config.clone())
        .map_err(|e| format!("Failed to build Candle Whisper model: {}", e))?;

    let mel_bytes = match config.num_mel_bins {
        80 => include_bytes!("../mel_filters_80.bytes").as_slice(),
        128 => include_bytes!("../mel_filters_128.bytes").as_slice(),
        n => return Err(format!("Unsupported num_mel_bins: {} (expected 80 or 128)", n)),
    };
    let mut mel_filters = vec![0f32; mel_bytes.len() / 4];
    <byteorder::LittleEndian as byteorder::ByteOrder>::read_f32_into(mel_bytes, &mut mel_filters);

    Ok(LoadedEngine::CandleSafetensors {
        model,
        tokenizer,
        config,
        mel_filters,
        device,
    })
}

fn resolve_python_for_mlx() -> Result<String, String> {
    for candidate in ["python3", "python"] {
        let ok = Command::new(candidate)
            .args(["-c", "import mlx_whisper"])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if ok {
            return Ok(candidate.to_string());
        }
    }
    Err(
        "mlx_whisper Python package not found. Install it on Apple Silicon with: pip install mlx-whisper"
            .to_string(),
    )
}

#[tauri::command]
async fn load_whisper_model(
    app: AppHandle,
    state: State<'_, AppState>,
    folder_path: String,
    backend_override: String, // "auto" | "gguf_ggml" | "safetensors" | "mlx"
    file_name: Option<String>,
) -> Result<LoadModelResponse, String> {
    if state.is_listening.load(Ordering::SeqCst) {
        return Err("Stop speaking before loading another model.".to_string());
    }

    let folder = PathBuf::from(&folder_path);
    let scan = scan_directory(&folder)?;
    let chosen_backend = if backend_override == "auto" {
        scan.detected_backend.clone()
    } else {
        backend_override
    };

    if chosen_backend == "unknown" {
        return Err(scan.summary);
    }

    let chosen_file = match file_name {
        Some(name) if !name.trim().is_empty() => name,
        _ => scan
            .checkpoint_files
            .first()
            .cloned()
            .unwrap_or_else(|| folder.file_name().unwrap_or_default().to_string_lossy().to_string()),
    };

    emit_status(
        &app,
        format!("Loading '{}' using [{}] engine...", chosen_file, chosen_backend),
    );

    let engine_arc = state.engine.clone();
    let app_clone = app.clone();
    let backend_clone = chosen_backend.clone();
    let file_clone = chosen_file.clone();

    let (display_name, backend_label) = tauri::async_runtime::spawn_blocking(move || {
        let (loaded, disp, b_label) = match backend_clone.as_str() {
            "gguf_ggml" => {
                let full_path = folder.join(&file_clone);
                if !full_path.is_file() {
                    return Err(format!("Checkpoint not found: {}", full_path.display()));
                }
                let ext = full_path
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("bin")
                    .to_uppercase();
                let ctx = WhisperContext::new_with_params(
                    &full_path.to_string_lossy(),
                    WhisperContextParameters::default(),
                )
                .map_err(|e| format!("whisper.cpp load error: {:?}", e))?;

                (
                    LoadedEngine::WhisperCpp {
                        ctx,
                        format_label: ext.clone(),
                    },
                    file_clone.clone(),
                    format!("whisper.cpp ({})", ext),
                )
            }
            "safetensors" => {
                let eng = load_candle_safetensors_engine(&folder, &file_clone)?;
                (
                    eng,
                    file_clone.clone(),
                    "Candle Rust (Safetensors)".to_string(),
                )
            }
            "mlx" => {
                let py = resolve_python_for_mlx()?;
                (
                    LoadedEngine::MlxWhisper {
                        model_dir: folder.to_string_lossy().to_string(),
                        python_bin: py,
                    },
                    folder
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .to_string(),
                    "Apple MLX (mlx-whisper)".to_string(),
                )
            }
            other => return Err(format!("Unsupported backend: {}", other)),
        };

        let mut guard = engine_arc
            .lock()
            .map_err(|_| "Engine mutex poisoned".to_string())?;
        *guard = Some(loaded);

        emit_status(
            &app_clone,
            format!("Loaded '{}' [{}]. Ready to speak.", disp, b_label),
        );
        Ok::<(String, String), String>((disp, b_label))
    })
    .await
    .map_err(|e| format!("Task join error: {}", e))??;

    Ok(LoadModelResponse {
        model_name: display_name,
        backend_used: backend_label,
    })
}

fn transcribe_with_candle(
    model: &mut candle_whisper::model::Whisper,
    tokenizer: &Tokenizer,
    config: &WhisperConfig,
    mel_filters: &[f32],
    device: &Device,
    audio: &[f32],
    language: &str,
    translate: bool,
) -> Result<String, String> {
    let mel = candle_whisper::audio::pcm_to_mel(config, audio, mel_filters);
    let mel_len = mel.len();
    let mel = Tensor::from_vec(
        mel,
        (1, config.num_mel_bins, mel_len / config.num_mel_bins),
        device,
    )
    .map_err(|e| format!("Mel tensor error: {}", e))?;

    let audio_features = model
        .encoder
        .forward(&mel, true)
        .map_err(|e| format!("Encoder error: {}", e))?;

    let sot_token = tokenizer
        .token_to_id("<|startoftranscript|>")
        .ok_or("Missing <|startoftranscript|> token")?;
    let eot_token = tokenizer
        .token_to_id("")
        .ok_or("Missing  token")?;
    let task_token = if translate {
        tokenizer
            .token_to_id("<|translate|>")
            .ok_or("Missing <|translate|> token")?
    } else {
        tokenizer
            .token_to_id("<|transcribe|>")
            .ok_or("Missing <|transcribe|> token")?
    };
    let no_timestamps = tokenizer
        .token_to_id("<|notimestamps|>")
        .ok_or("Missing <|notimestamps|> token")?;

    let mut tokens = vec![sot_token];
    if !language.is_empty() && language != "auto" {
        if let Some(lang_id) = tokenizer.token_to_id(&format!("<|{}|>", language)) {
            tokens.push(lang_id);
        }
    }
    tokens.push(task_token);
    tokens.push(no_timestamps);

    let max_tokens = config.max_target_positions / 2;
    let mut generated = Vec::new();

    for i in 0..max_tokens {
        let tokens_t = Tensor::new(tokens.as_slice(), device)
            .and_then(|t| t.unsqueeze(0))
            .map_err(|e| format!("Token tensor error: {}", e))?;

        let ys = model
            .decoder
            .forward(&tokens_t, &audio_features, i == 0)
            .map_err(|e| format!("Decoder error: {}", e))?;

        let (_, seq_len, _) = ys.dims3().map_err(|e| format!("Dims error: {}", e))?;
        let logits = model
            .decoder
            .final_linear(&ys.i((..1, seq_len - 1..)).map_err(|e| format!("Slice error: {}", e))?)
            .and_then(|l| l.i(0))
            .and_then(|l| l.i(0))
            .map_err(|e| format!("Logits error: {}", e))?;

        let logits_vec: Vec<f32> = logits
            .to_vec1()
            .map_err(|e| format!("Logits to_vec1 error: {}", e))?;

        let next_token = logits_vec
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(idx, _)| idx as u32)
            .unwrap_or(eot_token);

        if next_token == eot_token || tokens.len() >= config.max_target_positions {
            break;
        }
        tokens.push(next_token);
        generated.push(next_token);
    }

    model.reset_kv_cache();
    let decoded = tokenizer
        .decode(&generated, true)
        .map_err(|e| format!("Tokenizer decode error: {}", e))?;
    Ok(decoded.trim().to_string())
}

fn transcribe_with_mlx(
    python_bin: &str,
    model_dir: &str,
    audio: &[f32],
    language: &str,
    translate: bool,
) -> Result<String, String> {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let wav_path = std::env::temp_dir().join(format!("whisper_mlx_chunk_{}.wav", ts));

    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: WHISPER_SAMPLE_RATE as u32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };

    {
        let mut writer = hound::WavWriter::create(&wav_path, spec)
            .map_err(|e| format!("WAV write error: {}", e))?;
        for &s in audio {
            let clamped = (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
            writer
                .write_sample(clamped)
                .map_err(|e| format!("WAV sample write error: {}", e))?;
        }
        writer
            .finalize()
            .map_err(|e| format!("WAV finalize error: {}", e))?;
    }

    let task = if translate { "translate" } else { "transcribe" };
    let py_script = r#"
import sys, mlx_whisper
wav_path, model_dir, task, lang = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
kwargs = {"path_or_hf_repo": model_dir, "task": task}
if lang and lang != "auto":
    kwargs["language"] = lang
res = mlx_whisper.transcribe(wav_path, **kwargs)
print(res.get("text", "").strip())
"#;

    let output = Command::new(python_bin)
        .args([
            "-c",
            py_script,
            &wav_path.to_string_lossy(),
            model_dir,
            task,
            language,
        ])
        .output();

    let _ = fs::remove_file(&wav_path);

    let out = output.map_err(|e| format!("Failed to spawn MLX process: {}", e))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("MLX transcription failed: {}", stderr.trim()));
    }

    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

#[tauri::command]
fn start_live_speech(
    app: AppHandle,
    state: State<'_, AppState>,
    language: String,
    translate: bool,
    pause_sec: f32,
    max_chunk_sec: f32,
) -> Result<(), String> {
    {
        let guard = state
            .engine
            .lock()
            .map_err(|_| "Engine mutex poisoned".to_string())?;
        if guard.is_none() {
            return Err("Load a Whisper model first.".to_string());
        }
    }

    if state.is_listening.swap(true, Ordering::SeqCst) {
        return Ok(());
    }

    let is_listening = state.is_listening.clone();
    let engine_arc = state.engine.clone();
    let app_handle = app.clone();

    thread::spawn(move || {
        let host = cpal::default_host();
        let device = match host.default_input_device() {
            Some(d) => d,
            None => {
                emit_status(&app_handle, "Error: No microphone input device found.");
                is_listening.store(false, Ordering::SeqCst);
                return;
            }
        };

        let config = match device.default_input_config() {
            Ok(c) => c,
            Err(e) => {
                emit_status(&app_handle, format!("Microphone config error: {}", e));
                is_listening.store(false, Ordering::SeqCst);
                return;
            }
        };

        let channels = config.channels() as usize;
        let sample_rate = config.sample_rate().0;
        let (tx, rx) = mpsc::channel::<Vec<f32>>();

        let stream_result = match config.sample_format() {
            cpal::SampleFormat::F32 => device.build_input_stream(
                &config.into(),
                move |data: &[f32], _| {
                    let _ = tx.send(resample_to_16k_mono(data, channels, sample_rate));
                },
                |err| eprintln!("Audio stream error: {}", err),
                None,
            ),
            cpal::SampleFormat::I16 => device.build_input_stream(
                &config.into(),
                move |data: &[i16], _| {
                    let float_data: Vec<f32> =
                        data.iter().map(|&s| s as f32 / i16::MAX as f32).collect();
                    let _ = tx.send(resample_to_16k_mono(&float_data, channels, sample_rate));
                },
                |err| eprintln!("Audio stream error: {}", err),
                None,
            ),
            fmt => {
                emit_status(&app_handle, format!("Unsupported mic sample format: {:?}", fmt));
                is_listening.store(false, Ordering::SeqCst);
                return;
            }
        };

        let stream = match stream_result {
            Ok(s) => s,
            Err(e) => {
                emit_status(&app_handle, format!("Failed to open mic stream: {}", e));
                is_listening.store(false, Ordering::SeqCst);
                return;
            }
        };

        if let Err(e) = stream.play() {
            emit_status(&app_handle, format!("Failed to start mic stream: {}", e));
            is_listening.store(false, Ordering::SeqCst);
            return;
        }

        emit_status(&app_handle, "Listening... speak into your microphone.");

        let mut speech_buffer: Vec<f32> = Vec::new();
        let mut has_speech = false;
        let mut silent_seconds = 0.0_f32;
        let rms_threshold = 0.015_f32;

        let flush_and_transcribe = |buf: &mut Vec<f32>, has_sp: &mut bool, sil_sec: &mut f32| {
            if !*has_sp || buf.len() < (WHISPER_SAMPLE_RATE / 3) {
                buf.clear();
                *has_sp = false;
                *sil_sec = 0.0;
                return;
            }

            let audio = std::mem::take(buf);
            *has_sp = false;
            *sil_sec = 0.0;

            let mut guard = match engine_arc.lock() {
                Ok(g) => g,
                Err(_) => return,
            };
            let Some(engine) = guard.as_mut() else {
                return;
            };

            let result = match engine {
                LoadedEngine::WhisperCpp { ctx, .. } => match ctx.create_state() {
                    Ok(mut st) => {
                        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
                        params.set_print_special(false);
                        params.set_print_progress(false);
                        params.set_print_realtime(false);
                        params.set_print_timestamps(false);
                        params.set_translate(translate);
                        params.set_n_threads(4);
                        if language.is_empty() || language == "auto" {
                            params.set_language(None);
                        } else {
                            params.set_language(Some(&language));
                        }
                        if let Err(e) = st.full(params, &audio) {
                            Err(format!("whisper.cpp error: {:?}", e))
                        } else {
                            let n = st.full_n_segments().unwrap_or(0);
                            let mut out = String::new();
                            for i in 0..n {
                                if let Ok(t) = st.full_get_segment_text(i) {
                                    out.push_str(&t);
                                }
                            }
                            Ok(out.trim().to_string())
                        }
                    }
                    Err(e) => Err(format!("whisper.cpp state error: {:?}", e)),
                },
                LoadedEngine::CandleSafetensors {
                    model,
                    tokenizer,
                    config,
                    mel_filters,
                    device,
                } => transcribe_with_candle(
                    model,
                    tokenizer,
                    config,
                    mel_filters,
                    device,
                    &audio,
                    &language,
                    translate,
                ),
                LoadedEngine::MlxWhisper {
                    model_dir,
                    python_bin,
                } => transcribe_with_mlx(python_bin, model_dir, &audio, &language, translate),
            };

            match result {
                Ok(text) if !text.is_empty() => {
                    let _ = app_handle.emit("whisper://transcript", TranscriptEvent { text });
                }
                Err(err_msg) => emit_status(&app_handle, err_msg),
                _ => {}
            }
        };

        while is_listening.load(Ordering::SeqCst) {
            if let Ok(chunk) = rx.recv_timeout(Duration::from_millis(100)) {
                if chunk.is_empty() {
                    continue;
                }
                let chunk_sec = chunk.len() as f32 / WHISPER_SAMPLE_RATE as f32;
                let rms = (chunk.iter().map(|s| s * s).sum::<f32>() / chunk.len() as f32).sqrt();

                if rms >= rms_threshold {
                    speech_buffer.extend_from_slice(&chunk);
                    has_speech = true;
                    silent_seconds = 0.0;
                } else if has_speech {
                    speech_buffer.extend_from_slice(&chunk);
                    silent_seconds += chunk_sec;
                }

                let buffered_sec = speech_buffer.len() as f32 / WHISPER_SAMPLE_RATE as f32;
                if has_speech && (silent_seconds >= pause_sec || buffered_sec >= max_chunk_sec) {
                    flush_and_transcribe(&mut speech_buffer, &mut has_speech, &mut silent_seconds);
                }
            }
        }

        if has_speech {
            flush_and_transcribe(&mut speech_buffer, &mut has_speech, &mut silent_seconds);
        }

        drop(stream);
        emit_status(&app_handle, "Stopped listening.");
    });

    Ok(())
}

#[tauri::command]
fn stop_live_speech(state: State<'_, AppState>) {
    state.is_listening.store(false, Ordering::SeqCst);
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_dialog::init())
        .manage(AppState {
            engine: Arc::new(Mutex::new(None)),
            is_listening: Arc::new(AtomicBool::new(false)),
        })
        .invoke_handler(tauri::generate_handler![
            inspect_model_folder,
            load_whisper_model,
            start_live_speech,
            stop_live_speech,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
