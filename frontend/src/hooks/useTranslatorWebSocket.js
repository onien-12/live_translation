import { useRef, useState, useCallback } from "react";

export function useTranslatorWebSocket({ onResult, onPartial }) {
  const wsRef = useRef(null);
  const [status, setStatus] = useState({ state: "idle", message: "" });

  const connect = useCallback((onOpen) => {
    const wsUrl =
      (location.protocol === "https:" ? "wss:" : "ws:") +
      "//" +
      location.host +
      "/ws";
    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;

    ws.onopen = () => {
      setStatus({ state: "connected", message: "" });
      onOpen?.();
    };
    ws.onmessage = (event) => {
      const msg = JSON.parse(event.data);
      if (msg.type === "status") {
        setStatus({ state: msg.state, message: msg.message || "" });
      } else if (msg.type === "result") {
        onResult?.({
          src: msg.src || "",
          tgt: msg.tgt || "",
          audio: msg.audio || null,
          format: msg.format || "mp3",
        });
      } else if (msg.type === "partial") {
        onPartial?.(msg.src || "");
      }
    };
    ws.onerror = () =>
      setStatus({ state: "error", message: "Ошибка соединения" });
    ws.onclose = () =>
      setStatus({ state: "idle", message: "Остановлено" });
  }, [onResult, onPartial]);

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
