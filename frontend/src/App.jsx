import { useState, useRef, useCallback } from "react";
import { useTranslatorWebSocket } from "./hooks/useTranslatorWebSocket.js";
import { useAudioCapture } from "./hooks/useAudioCapture.js";
import { AudioPlayer } from "./utils/audio.js";
import StatusBar from "./components/StatusBar.jsx";
import Meter from "./components/Meter.jsx";
import TextBox from "./components/TextBox.jsx";
import LanguageSelector from "./components/LanguageSelector.jsx";

const LANGUAGES = [
  { code: "ru", name: "🇷🇺 Русский" },
  { code: "en", name: "🇬🇧 English" },
  { code: "fr", name: "🇫🇷 Français" },
  { code: "es", name: "🇪🇸 Español" },
  { code: "de", name: "🇩🇪 Deutsch" },
  { code: "it", name: "🇮🇹 Italiano" },
  { code: "ja", name: "🇯🇵 日本語" },
  { code: "zh", name: "🇨🇳 中文" },
  { code: "pt", name: "🇵🇹 Português" },
  { code: "uk", name: "🇺🇦 Українська" },
  { code: "pl", name: "🇵🇱 Polski" },
  { code: "tr", name: "🇹🇷 Türkçe" },
  { code: "ar", name: "🇸🇦 العربية" },
  { code: "ko", name: "🇰🇷 한국어" },
  { code: "hi", name: "🇮🇳 हिन्दी" },
];

const MAX_BUFFER = 2.5;

export default function App() {
  const [srcLang, setSrcLang] = useState("ru");
  const [tgtLang, setTgtLang] = useState("fr");
  const [partialText, setPartialText] = useState("");
  const [currentSrc, setCurrentSrc] = useState("");
  const [currentTgt, setCurrentTgt] = useState("");
  const [queueCount, setQueueCount] = useState(0);
  const playerRef = useRef(null);
  const configRef = useRef({ src: "ru", tgt: "fr" });

  const append = (prev, next) =>
    (prev + " " + (next || "")).replace(/\s+/g, " ").trimStart().slice(-240);

  const handleResult = useCallback(({ src, tgt, audio }) => {
    setCurrentSrc((p) => append(p, src));
    setCurrentTgt((p) => append(p, tgt));
    const player = playerRef.current;
    if (player && audio) {
      player.enqueue(audio);
      setQueueCount(player.pendingCount);
    }
  }, []);

  const handlePartial = useCallback((text) => {
    setPartialText(text);
  }, []);

  const handlePlay = useCallback(() => {
    setQueueCount(playerRef.current?.pendingCount || 0);
  }, []);

  const { status, connect, disconnect, send } = useTranslatorWebSocket({
    onResult: handleResult,
    onPartial: handlePartial,
  });

  const { start, stop, resetBuffer, active, level, bufferedSeconds } =
    useAudioCapture({ send });

  const handleToggle = async () => {
    if (active) {
      stop();
      disconnect();
      playerRef.current?.reset();
      setQueueCount(0);
      setPartialText("");
      setCurrentSrc("");
      setCurrentTgt("");
      return;
    }

    configRef.current = { src: srcLang, tgt: tgtLang };

    const audioCtx = new AudioContext();  
    playerRef.current = new AudioPlayer(audioCtx, 8, handlePlay, 1.15);

    connect(() => send({ type: "config", src: srcLang, tgt: tgtLang }));

    try {
      await start();
    } catch (e) {
      disconnect();
      audioCtx.close();
    }
  };

  const swapLanguages = () => {
    setSrcLang(tgtLang);
    setTgtLang(srcLang);
  };

  return (
    <div className="app">
      <h1>translation</h1>
      <div className="subtitle">Real-time speech translation</div>

      <LanguageSelector
        languages={LANGUAGES}
        srcLang={srcLang}
        tgtLang={tgtLang}
        onSrcChange={setSrcLang}
        onTgtChange={setTgtLang}
        onSwap={swapLanguages}
        disabled={active}
      />

      <StatusBar status={status} queueCount={queueCount} />

      <div className="meters">
        <Meter label="level:" value={Math.max(0, (level - 0.02) * 5)} max={1} unit="%" />
        <Meter
          label="buffer:"
          value={bufferedSeconds}
          max={MAX_BUFFER}
          unit="s"
        />
      </div>

      <div className="texts">
        <TextBox
          flag={LANGUAGES.find((l) => l.code === srcLang)?.name.split(" ")[0] || "🎤"}
          title="Source"
          text={currentSrc}
          partial={partialText}
          className="ru"
        />
        <TextBox
          flag={LANGUAGES.find((l) => l.code === tgtLang)?.name.split(" ")[0] || "🔊"}
          title="Target"
          text={currentTgt}
          className="fr"
        />
      </div>

      <button
        className={`start-btn ${active ? "active" : ""}`}
        onClick={handleToggle}
        disabled={status.state === "connected" && !active}
      >
        {active ? "Стоп" : "Старт"}
      </button>

      <div className="help">
        <b>How to use:</b> Select languages, click "Start", allow microphone.
        Speak a phrase, then pause ~0.5s. Yellow indicator = transcribing.
        Green = ready for next phrase.
      </div>
    </div>
  );
}
