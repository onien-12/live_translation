import { useState, useRef, useCallback, useEffect } from "react";
import { useTranslatorWebSocket } from "./hooks/useTranslatorWebSocket.js";
import { useAudioCapture } from "./hooks/useAudioCapture.js";
import { AudioPlayer } from "./utils/audio.js";
import StatusBar from "./components/StatusBar.jsx";
import Meter from "./components/Meter.jsx";
import TextBox from "./components/TextBox.jsx";

const MAX_BUFFER = 2.5;

export default function App() {
  const [ruText, setRuText] = useState("");
  const [frText, setFrText] = useState("");
  const [queueCount, setQueueCount] = useState(0);
  const playerRef = useRef(null);

  // text to be played when audio arrives
  const pendingTextRef = useRef(null);

  const handleText = useCallback(({ ru, fr }) => {
    pendingTextRef.current = { ru, fr };
  }, []);

  const handleAudio = useCallback((b64) => {
    const text = pendingTextRef.current;
    pendingTextRef.current = null;
    playerRef.current?.enqueue(b64, text);
    setQueueCount(playerRef.current?.pendingCount || 0);
  }, []);

  const { status, connect, disconnect, send } = useTranslatorWebSocket({
    onText: handleText,
    onAudio: handleAudio,
  });

  const { start, stop, resetBuffer, active, level, bufferedSeconds } =
    useAudioCapture({ send });

  useEffect(() => {
    if (status.state === "transcribing") {
      resetBuffer();
    }
    if (status.state === "listening" && pendingTextRef.current) {
      setRuText(pendingTextRef.current.ru);
      setFrText(pendingTextRef.current.fr);
      pendingTextRef.current = null;
    }
  }, [status.state, resetBuffer]);

  const handleToggle = async () => {
    if (active) {
      stop();
      disconnect();
      playerRef.current?.reset();
      setQueueCount(0);
      pendingTextRef.current = null;
      return;
    }

    const audioCtx = new AudioContext({ sampleRate: 16000 });
    playerRef.current = new AudioPlayer(audioCtx, 2, (text) => {
      if (text) {
        setRuText(text.ru);
        setFrText(text.fr);
      }
      setQueueCount(playerRef.current?.pendingCount || 0);
    });

    connect();
    try {
      await start();
    } catch (e) {
      disconnect();
      audioCtx.close();
    }
  };

  return (
    <div className="app">
      <h1>Переводчик ru-fr</h1>

      <StatusBar status={status} queueCount={queueCount} />

      <div className="meters">
        <Meter label="level:" value={level * 5} max={1} unit="%" />
        <Meter
          label="current buffer:"
          value={bufferedSeconds}
          max={MAX_BUFFER}
          unit="s"
        />
      </div>

      <div className="texts">
        <TextBox
          flag="🇷🇺"
          title="Русский"
          text={ruText}
          className="ru"
        />
        <TextBox
          flag="🇫🇷"
          title="Французский"
          text={frText}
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
    </div>
  );
}
