export function floatToPcm16Base64(floats) {
  const int16 = new Int16Array(floats.length);
  for (let i = 0; i < floats.length; i++) {
    const s = Math.max(-1, Math.min(1, floats[i]));
    int16[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  const bytes = new Uint8Array(int16.buffer);
  let bin = "";
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin);
}

export function base64ToUint8(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export function computeRMS(floats) {
  let sum = 0;
  for (let i = 0; i < floats.length; i++) sum += floats[i] * floats[i];
  return Math.sqrt(sum / floats.length);
}

export class AudioPlayer {
  constructor(audioCtx, maxQueue = 2, onPlay = null) {
    this.audioCtx = audioCtx;
    this.maxQueue = maxQueue;
    this.onPlay = onPlay;
    this.queue = [];
    this.isPlaying = false;
  }

  enqueue(b64, meta) {
    while (this.queue.length >= this.maxQueue) this.queue.shift();
    this.queue.push({ b64, meta });
    if (!this.isPlaying) this._playNext();
  }

  _playNext() {
    if (this.queue.length === 0) {
      this.isPlaying = false;
      return;
    }
    this.isPlaying = true;
    const { b64, meta } = this.queue.shift();
    if (this.onPlay) this.onPlay(meta);
    const bytes = base64ToUint8(b64);
    const arrayBuf = bytes.buffer.slice(
      bytes.byteOffset,
      bytes.byteOffset + bytes.byteLength
    );
    this.audioCtx
      .decodeAudioData(arrayBuf)
      .then((decoded) => {
        const src = this.audioCtx.createBufferSource();
        src.buffer = decoded;
        src.connect(this.audioCtx.destination);
        src.onended = () => this._playNext();
        src.start();
      })
      .catch(() => this._playNext());
  }

  get pendingCount() {
    return this.queue.length + (this.isPlaying ? 1 : 0);
  }

  reset() {
    this.queue = [];
    this.isPlaying = false;
  }
}
