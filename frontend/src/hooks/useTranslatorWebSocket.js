import { useRef, useState, useCallback } from "react";

export function useTranslatorWebSocket({ onText, onAudio }) {
  const wsRef = useRef(null);
  const [status, setStatus] = useState({ state: "idle", message: "" });

  const connect = useCallback(() => {
    const wsUrl =
      (location.protocol === "https:" ? "wss:" : "ws:") +
      "//" +
      location.host +
      "/ws";
    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;

    ws.onopen = () => setStatus({ state: "connected", message: "" });
    ws.onmessage = (event) => {
      const msg = JSON.parse(event.data);
      if (msg.type === "status") {
        setStatus({ state: msg.state, message: msg.message || "" });
      } else if (msg.type === "text") {
        onText?.({ ru: msg.ru || "", fr: msg.fr || "" });
      } else if (msg.type === "audio") {
        onAudio?.(msg.data, msg.format || "mp3");
      }
    };
    ws.onerror = () =>
      setStatus({ state: "error", message: "Ошибка соединения" });
    ws.onclose = () =>
      setStatus({ state: "idle", message: "Остановлено" });
  }, [onText, onAudio]);

  const send = useCallback((data) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(data));
    }
  }, []);

  const disconnect = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "stop" }));
    }
    wsRef.current?.close();
    wsRef.current = null;
  }, []);

  return { status, connect, disconnect, send };
}
