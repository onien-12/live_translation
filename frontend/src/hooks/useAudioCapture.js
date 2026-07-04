import { useRef, useState, useCallback } from "react";
import { floatToPcm16Base64, computeRMS } from "../utils/audio.js";

const SAMPLE_RATE = 16000;
const SEND_SAMPLES = 8192;

export function useAudioCapture({ send }) {
  const audioCtxRef = useRef(null);
  const streamRef = useRef(null);
  const sourceRef = useRef(null);
  const scriptNodeRef = useRef(null);
  const analyserRef = useRef(null);
  const visualizerRef = useRef(null);
  const bufferRef = useRef([]);

  const [active, setActive] = useState(false);
  const [level, setLevel] = useState(0);
  const [bufferedSeconds, setBufferedSeconds] = useState(0);

  const start = useCallback(async () => {
    const audioCtx = new AudioContext({ sampleRate: SAMPLE_RATE });
    audioCtxRef.current = audioCtx;
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        sampleRate: SAMPLE_RATE,
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
    streamRef.current = stream;

    const source = audioCtx.createMediaStreamSource(stream);
    sourceRef.current = source;
    const scriptNode = audioCtx.createScriptProcessor(SEND_SAMPLES, 1, 1);
    scriptNodeRef.current = scriptNode;
    source.connect(scriptNode);
    scriptNode.connect(audioCtx.destination);

    const analyser = audioCtx.createAnalyser();
    analyser.fftSize = 1024;
    analyserRef.current = analyser;
    source.connect(analyser);

    scriptNode.onaudioprocess = (e) => {
      const input = e.inputBuffer.getChannelData(0);
      bufferRef.current.push(new Float32Array(input));

      const total = bufferRef.current.length * SEND_SAMPLES;
      if (total >= SEND_SAMPLES) {
        const combined = new Float32Array(SEND_SAMPLES);
        let offset = 0;
        for (const chunk of bufferRef.current) {
          const len = Math.min(chunk.length, SEND_SAMPLES - offset);
          combined.set(chunk.subarray(0, len), offset);
          offset += len;
        }
        bufferRef.current = [];

        const rms = computeRMS(combined);
        if (rms > 0.004) {
          const b64 = floatToPcm16Base64(combined);
          send({ type: "audio", data: b64, rms });
        }
        setBufferedSeconds((s) => s + SEND_SAMPLES / SAMPLE_RATE);
      }
    };

    const buf = new Float32Array(analyser.fftSize);
    visualizerRef.current = setInterval(() => {
      analyser.getFloatTimeDomainData(buf);
      setLevel(computeRMS(buf));
    }, 80);

    setActive(true);
  }, [send]);

  const stop = useCallback(() => {
    if (visualizerRef.current) {
      clearInterval(visualizerRef.current);
      visualizerRef.current = null;
    }
    try {
      scriptNodeRef.current?.disconnect();
      analyserRef.current?.disconnect();
      sourceRef.current?.disconnect();
    } catch {}
    streamRef.current?.getTracks().forEach((t) => t.stop());
    audioCtxRef.current?.close().catch(() => {});
    scriptNodeRef.current = null;
    analyserRef.current = null;
    sourceRef.current = null;
    streamRef.current = null;
    audioCtxRef.current = null;
    bufferRef.current = [];
    setActive(false);
    setLevel(0);
    setBufferedSeconds(0);
  }, []);

  const resetBuffer = useCallback(() => {
    setBufferedSeconds(0);
  }, []);

  return { start, stop, resetBuffer, active, level, bufferedSeconds };
}
