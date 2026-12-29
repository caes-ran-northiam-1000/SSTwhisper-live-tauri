import { useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { open } from "@tauri-apps/plugin-dialog";
import "./App.css";

interface TranscriptEvent {
  text: string;
}

interface StatusEvent {
  message: string;
}

interface FolderScanResult {
  detected_backend: string;
  checkpoint_files: string[];
  summary: string;
}

interface LoadModelResponse {
  model_name: string;
  backend_used: string;
}

const LANGUAGES = [
  { label: "English (en)", code: "en" },
  { label: "Auto-detect", code: "auto" },
  { label: "Spanish (es)", code: "es" },
  { label: "French (fr)", code: "fr" },
  { label: "German (de)", code: "de" },
  { label: "Japanese (ja)", code: "ja" },
  { label: "Chinese (zh)", code: "zh" },
  { label: "Hindi (hi)", code: "hi" },
  { label: "Nepali (ne)", code: "ne" },
];

export default function App() {
  const [folderPath, setFolderPath] = useState("");
  const [backendChoice, setBackendChoice] = useState("auto");
  const [checkpointFiles, setCheckpointFiles] = useState<string[]>([]);
  const [selectedFile, setSelectedFile] = useState("");

  const [loadedModel, setLoadedModel] = useState<string | null>(null);
  const [loadedBackend, setLoadedBackend] = useState<string | null>(null);

  const [language, setLanguage] = useState("en");
  const [translate, setTranslate] = useState(false);
  const [pauseSec, setPauseSec] = useState(0.8);
  const [maxChunkSec, setMaxChunkSec] = useState(12);

  const [isLoadingModel, setIsLoadingModel] = useState(false);
  const [isListening, setIsListening] = useState(false);
  const [status, setStatus] = useState(
    "Select a model folder (.gguf, .bin, .safetensors, or MLX) and click Load Model."
  );
  const [transcript, setTranscript] = useState("");

  const transcriptRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    const unlistenTranscript = listen<TranscriptEvent>("whisper://transcript", (event) => {
      const piece = event.payload.text.trim();
      if (!piece) return;
      setTranscript((prev) => {
        const sep = prev.length === 0 || prev.endsWith(" ") || prev.endsWith("\n") ? "" : " ";
        return prev + sep + piece + " ";
      });
    });

    const unlistenStatus = listen<StatusEvent>("whisper://status", (event) => {
      setStatus(event.payload.message);
      if (
        event.payload.message.startsWith("Stopped") ||
        event.payload.message.startsWith("Error")
      ) {
        setIsListening(false);
      }
    });

    return () => {
      unlistenTranscript.then((f) => f());
      unlistenStatus.then((f) => f());
    };
  }, []);

  useEffect(() => {
    if (transcriptRef.current) {
      transcriptRef.current.scrollTop = transcriptRef.current.scrollHeight;
    }
  }, [transcript]);

  async function scanSelectedFolder(dir: string) {
    try {
      const scan = await invoke<FolderScanResult>("inspect_model_folder", { folderPath: dir });
      setCheckpointFiles(scan.checkpoint_files);
      setSelectedFile(scan.checkpoint_files[0] ?? "");
      setStatus(`${scan.summary}. Click "Load Model".`);
    } catch (err) {
      setCheckpointFiles([]);
      setSelectedFile("");
      setStatus(String(err));
    }
  }

  async function handleBrowseFolder() {
    const selected = await open({
      directory: true,
      multiple: false,
      title: "Select Local Whisper Model Folder (.gguf, .bin, .safetensors, or MLX)",
    });

    if (typeof selected === "string") {
      setFolderPath(selected);
      await scanSelectedFolder(selected);
    }
  }

  async function handleLoadModel() {
    if (!folderPath.trim()) {
      setStatus("Select a model folder first.");
      return;
    }

    setIsLoadingModel(true);
    try {
      const res = await invoke<LoadModelResponse>("load_whisper_model", {
        folderPath: folderPath.trim(),
        backendOverride: backendChoice,
        fileName: selectedFile || null,
      });
      setLoadedModel(res.model_name);
      setLoadedBackend(res.backend_used);
    } catch (err) {
      setStatus(`Load failed: ${String(err)}`);
    } finally {
      setIsLoadingModel(false);
    }
  }

  async function handleToggleSpeak() {
    if (!isListening) {
      try {
        await invoke("start_live_speech", {
          language,
          translate,
          pauseSec,
          maxChunkSec,
        });
        setIsListening(true);
      } catch (err) {
        setStatus(String(err));
      }
    } else {
      await invoke("stop_live_speech");
      setIsListening(false);
    }
  }

  async function handleCopy() {
    await navigator.clipboard.writeText(transcript.trim());
    setStatus("Copied transcript to clipboard.");
  }

  return (
    <main className="container">
      <h1>Whisper Live Speech-to-Text</h1>

      <section className="card">
        <h2>1. Local Model Folder (GGUF / GGML / Safetensors / MLX)</h2>
        <div className="row">
          <input
            type="text"
            value={folderPath}
            onChange={(e) => setFolderPath(e.target.value)}
            onBlur={() => folderPath.trim() && scanSelectedFolder(folderPath.trim())}
            placeholder="/path/to/model/folder"
            disabled={isListening || isLoadingModel}
          />
          <button onClick={handleBrowseFolder} disabled={isListening || isLoadingModel}>
            Browse Folder...
          </button>
          <button
            className="primary"
            onClick={handleLoadModel}
            disabled={!folderPath.trim() || isListening || isLoadingModel}
          >
            {isLoadingModel ? "Loading..." : "Load Model"}
          </button>
        </div>

        <div className="row" style={{ marginTop: 10 }}>
          <label className="inline-label">
            Format / Engine:
            <select
              value={backendChoice}
              onChange={(e) => setBackendChoice(e.target.value)}
              disabled={isListening || isLoadingModel}
            >
              <option value="auto">Auto-detect from folder</option>
              <option value="gguf_ggml">GGUF / GGML (.gguf, .bin)</option>
              <option value="safetensors">Safetensors (Candle Rust)</option>
              <option value="mlx">Apple MLX (mlx-whisper)</option>
            </select>
          </label>

          {checkpointFiles.length > 0 && (
            <label className="inline-label" style={{ flex: 1 }}>
              Checkpoint file:
              <select
                value={selectedFile}
                onChange={(e) => setSelectedFile(e.target.value)}
                disabled={isListening || isLoadingModel}
              >
                {checkpointFiles.map((f) => (
                  <option key={f} value={f}>
                    {f}
                  </option>
                ))}
              </select>
            </label>
          )}
        </div>

        <p className="meta">
          Loaded model: <strong>{loadedModel ?? "None"}</strong>
          {loadedBackend ? ` — Engine: ${loadedBackend}` : ""}
        </p>
      </section>

      <section className="card">
        <h2>2. Live Microphone Settings</h2>
        <div className="grid">
          <label>
            Language
            <select
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
              disabled={isListening}
            >
              {LANGUAGES.map((l) => (
                <option key={l.code} value={l.code}>
                  {l.label}
                </option>
              ))}
            </select>
          </label>

          <label>
            Pause flush (sec)
            <input
              type="number"
              step="0.1"
              min="0.3"
              max="3.0"
              value={pauseSec}
              onChange={(e) => setPauseSec(parseFloat(e.target.value) || 0.8)}
              disabled={isListening}
            />
          </label>

          <label>
            Max chunk (sec)
            <input
              type="number"
              step="1"
              min="3"
              max="30"
              value={maxChunkSec}
              onChange={(e) => setMaxChunkSec(parseFloat(e.target.value) || 12)}
              disabled={isListening}
            />
          </label>

          <label className="checkbox">
            <input
              type="checkbox"
              checked={translate}
              onChange={(e) => setTranslate(e.target.checked)}
              disabled={isListening}
            />
            Translate to English
          </label>
        </div>
      </section>

      <section className="actions">
        <button
          className={isListening ? "danger" : "primary"}
          onClick={handleToggleSpeak}
          disabled={!loadedModel || isLoadingModel}
        >
          {isListening ? "Stop Speaking" : "Start Speaking"}
        </button>

        <div className="spacer" />

        <button onClick={() => setTranscript("")}>Clear</button>
        <button onClick={handleCopy} disabled={!transcript.trim()}>
          Copy Text
        </button>
      </section>

      <div className="status">{status}</div>

      <section className="card grow">
        <h2>Live Transcript</h2>
        <textarea
          ref={transcriptRef}
          value={transcript}
          onChange={(e) => setTranscript(e.target.value)}
          placeholder="Click 'Start Speaking' and talk into your microphone..."
        />
      </section>
    </main>
  );
}
