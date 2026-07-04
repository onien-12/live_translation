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
  constructor(audioCtx, maxQueue = 8, onPlay = null, playbackRate = 1.15) {
    this.audioCtx = audioCtx;
    this.maxQueue = maxQueue;
    this.onPlay = onPlay;
    this.playbackRate = playbackRate;
    this.queue = [];
    this.pumping = false;
    this.playhead = 0;
    this.active = new Set(); 
  }

  enqueue(b64) {
    while (this.queue.length >= this.maxQueue) this.queue.shift();
    this.queue.push(b64);
    this._pump();
  }

  async _pump() {
    if (this.pumping) return;
    this.pumping = true;
    while (this.queue.length > 0) {
      const b64 = this.queue.shift();
      const bytes = base64ToUint8(b64);
      const arrayBuf = bytes.buffer.slice(
        bytes.byteOffset,
        bytes.byteOffset + bytes.byteLength
      );
      let decoded;
      try {
        decoded = await this.audioCtx.decodeAudioData(arrayBuf);
      } catch {
        continue;
      }
      const now = this.audioCtx.currentTime;
      const startAt = Math.max(now, this.playhead);
      const src = this.audioCtx.createBufferSource();
      src.buffer = decoded;
      src.playbackRate.value = this.playbackRate;
      src.connect(this.audioCtx.destination);
      src.start(startAt);
      this.active.add(src);
      src.onended = () => {
        this.active.delete(src);
        if (this.onPlay) this.onPlay();
      };
      this.playhead = startAt + decoded.duration / this.playbackRate;
      if (this.onPlay) this.onPlay();
    }
    this.pumping = false;
  }

  get pendingCount() {
    const playing = this.playhead > this.audioCtx.currentTime ? 1 : 0;
    return this.queue.length + playing;
  }

  reset() {
    this.queue = [];
    for (const src of this.active) {
      try {
        src.onended = null;
        src.stop();
      } catch {}
    }
    this.active.clear();
    this.playhead = 0;
  }
}
