/**
 * Procedural Web Audio API Noir Soundscape & SFX Engine.
 * Zero external audio files required; lazy-initialized safely on first user gesture.
 */
export class AudioEngine {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private ambientGain: GainNode | null = null;
  private muted = false;
  private ambientStarted = false;

  private clockInterval: number | null = null;
  private clockTick = true;

  private phoneRingTimer: number | null = null;
  private phoneRinging = false;
  private phoneMasterGain: GainNode | null = null;

  private noiseBuffer: AudioBuffer | null = null;

  private ensureContext(): AudioContext | null {
    if (typeof window === 'undefined') return null;
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) return null;
      this.ctx = new AudioCtx();
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = this.muted ? 0 : 0.72;
      this.masterGain.connect(this.ctx.destination);

      this.ambientGain = this.ctx.createGain();
      this.ambientGain.gain.value = 0.55;
      this.ambientGain.connect(this.masterGain);

      this.noiseBuffer = this.createNoiseBuffer(this.ctx, 3.0);
    }
    if (this.ctx.state === 'suspended') {
      void this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  private createNoiseBuffer(ctx: AudioContext, durationSec: number): AudioBuffer {
    const length = Math.floor(ctx.sampleRate * durationSec);
    const buffer = ctx.createBuffer(1, length, ctx.sampleRate);
    const data = buffer.getChannelData(0);
    // Pink/brown-tinted noise for warmer rain & wood acoustics
    let lastOut = 0;
    for (let i = 0; i < length; i++) {
      const white = Math.random() * 2 - 1;
      lastOut = (lastOut + 0.06 * white) / 1.06;
      data[i] = Math.max(-1, Math.min(1, lastOut * 2.8 + white * 0.25));
    }
    return buffer;
  }

  startAmbient(): void {
    const ctx = this.ensureContext();
    if (!ctx || !this.ambientGain || !this.noiseBuffer) return;
    if (this.ambientStarted) return;
    this.ambientStarted = true;

    // 1. Muffled nighttime rain & distant wind bed
    const rainSrc = ctx.createBufferSource();
    rainSrc.buffer = this.noiseBuffer;
    rainSrc.loop = true;

    const rainBand = ctx.createBiquadFilter();
    rainBand.type = 'bandpass';
    rainBand.frequency.value = 680;
    rainBand.Q.value = 0.65;

    const rainLow = ctx.createBiquadFilter();
    rainLow.type = 'lowpass';
    rainLow.frequency.value = 1400;

    const rainGain = ctx.createGain();
    rainGain.gain.value = 0.14;

    // Slow wind LFO modulating rain filter cutoff
    const lfo = ctx.createOscillator();
    lfo.type = 'sine';
    lfo.frequency.value = 0.11;
    const lfoDepth = ctx.createGain();
    lfoDepth.gain.value = 180;
    lfo.connect(lfoDepth);
    lfoDepth.connect(rainBand.frequency);

    rainSrc.connect(rainBand);
    rainBand.connect(rainLow);
    rainLow.connect(rainGain);
    rainGain.connect(this.ambientGain);
    rainSrc.start();
    lfo.start();

    // 2. Deep dark room tone drone (barely perceptible noir weight)
    const roomOsc = ctx.createOscillator();
    roomOsc.type = 'sine';
    roomOsc.frequency.value = 54;
    const roomGain = ctx.createGain();
    roomGain.gain.value = 0.028;
    roomOsc.connect(roomGain);
    roomGain.connect(this.ambientGain);
    roomOsc.start();

    // 3. 1 Hz Mechanical Wall Clock Tick-Tock
    this.clockInterval = window.setInterval(() => {
      if (this.muted || !this.ctx || this.ctx.state !== 'running') return;
      this.playClockTick(this.clockTick);
      this.clockTick = !this.clockTick;
    }, 1000);
  }

  private playClockTick(isTick: boolean): void {
    if (!this.ctx || !this.ambientGain) return;
    const now = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    const gain = this.ctx.createGain();
    const filter = this.ctx.createBiquadFilter();

    osc.type = 'triangle';
    osc.frequency.setValueAtTime(isTick ? 1950 : 1580, now);
    osc.frequency.exponentialRampToValueAtTime(isTick ? 520 : 410, now + 0.022);

    filter.type = 'bandpass';
    filter.frequency.value = isTick ? 1800 : 1400;
    filter.Q.value = 3.2;

    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(isTick ? 0.065 : 0.052, now + 0.002);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.032);

    osc.connect(filter);
    filter.connect(gain);
    gain.connect(this.ambientGain);
    osc.start(now);
    osc.stop(now + 0.04);
  }

  setMuted(muted: boolean): void {
    this.muted = muted;
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(muted ? 0 : 0.72, this.ctx.currentTime, 0.04);
    }
  }

  isMuted(): boolean {
    return this.muted;
  }

  playFootstep(volume = 0.16): void {
    const ctx = this.ensureContext();
    if (!ctx || !this.masterGain || !this.noiseBuffer || this.muted) return;
    const now = ctx.currentTime;

    // Low wooden floorboard thud
    const osc = ctx.createOscillator();
    const oscGain = ctx.createGain();
    osc.type = 'sine';
    const basePitch = 92 + (Math.random() * 18 - 9);
    osc.frequency.setValueAtTime(basePitch, now);
    osc.frequency.exponentialRampToValueAtTime(36, now + 0.085);

    oscGain.gain.setValueAtTime(0.0001, now);
    oscGain.gain.linearRampToValueAtTime(volume * 0.9, now + 0.007);
    oscGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.095);

    osc.connect(oscGain);
    oscGain.connect(this.masterGain);
    osc.start(now);
    osc.stop(now + 0.105);

    // Subtle shoe scuff noise
    const src = ctx.createBufferSource();
    src.buffer = this.noiseBuffer;
    const filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.value = 460 + Math.random() * 140;

    const nGain = ctx.createGain();
    nGain.gain.setValueAtTime(0.0001, now);
    nGain.gain.linearRampToValueAtTime(volume * 0.55, now + 0.01);
    nGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.07);

    src.connect(filter);
    filter.connect(nGain);
    nGain.connect(this.masterGain);
    src.start(now, Math.random() * 1.5, 0.08);
  }

  playLampClick(): void {
    const ctx = this.ensureContext();
    if (!ctx || !this.masterGain || this.muted) return;
    const now = ctx.currentTime;

    const triggerClick = (offset: number, freq: number, amp: number): void => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'square';
      osc.frequency.setValueAtTime(freq, now + offset);
      osc.frequency.exponentialRampToValueAtTime(freq * 0.35, now + offset + 0.018);

      const hp = ctx.createBiquadFilter();
      hp.type = 'highpass';
      hp.frequency.value = 1100;

      gain.gain.setValueAtTime(0.0001, now + offset);
      gain.gain.linearRampToValueAtTime(amp, now + offset + 0.002);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + offset + 0.022);

      osc.connect(hp);
      hp.connect(gain);
      gain.connect(this.masterGain!);
      osc.start(now + offset);
      osc.stop(now + offset + 0.028);
    };

    triggerClick(0, 2800, 0.14);
    triggerClick(0.032, 3400, 0.18);
  }

  playDrawerSlide(): void {
    const ctx = this.ensureContext();
    if (!ctx || !this.masterGain || !this.noiseBuffer || this.muted) return;
    const now = ctx.currentTime;

    const src = ctx.createBufferSource();
    src.buffer = this.noiseBuffer;

    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.setValueAtTime(240, now);
    bp.frequency.linearRampToValueAtTime(340, now + 0.25);
    bp.frequency.linearRampToValueAtTime(190, now + 0.48);
    bp.Q.value = 1.6;

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.24, now + 0.06);
    gain.gain.setValueAtTime(0.20, now + 0.34);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.52);

    src.connect(bp);
    bp.connect(gain);
    gain.connect(this.masterGain);
    src.start(now, 0.2, 0.56);

    // Subtle wooden stop knock at end
    const knock = ctx.createOscillator();
    const kGain = ctx.createGain();
    knock.type = 'sine';
    knock.frequency.setValueAtTime(125, now + 0.44);
    knock.frequency.exponentialRampToValueAtTime(48, now + 0.51);
    kGain.gain.setValueAtTime(0.0001, now + 0.44);
    kGain.gain.linearRampToValueAtTime(0.16, now + 0.445);
    kGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.53);
    knock.connect(kGain);
    kGain.connect(this.masterGain);
    knock.start(now + 0.44);
    knock.stop(now + 0.55);
  }

  playPaperFlip(): void {
    const ctx = this.ensureContext();
    if (!ctx || !this.masterGain || !this.noiseBuffer || this.muted) return;
    const now = ctx.currentTime;

    const src = ctx.createBufferSource();
    src.buffer = this.noiseBuffer;

    const hp = ctx.createBiquadFilter();
    hp.type = 'bandpass';
    hp.frequency.setValueAtTime(1900, now);
    hp.frequency.exponentialRampToValueAtTime(3600, now + 0.11);
    hp.Q.value = 0.9;

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.22, now + 0.025);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.16);

    src.connect(hp);
    hp.connect(gain);
    gain.connect(this.masterGain);
    src.start(now, Math.random() * 1.2, 0.18);
  }

  playKeyPickup(): void {
    const ctx = this.ensureContext();
    if (!ctx || !this.masterGain || this.muted) return;
    const now = ctx.currentTime;

    const partials = [
      { delay: 0, freq: 3120, dur: 0.28, amp: 0.14 },
      { delay: 0.015, freq: 4780, dur: 0.24, amp: 0.10 },
      { delay: 0.065, freq: 3560, dur: 0.34, amp: 0.15 },
      { delay: 0.08, freq: 5420, dur: 0.26, amp: 0.09 },
    ];

    for (const p of partials) {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(p.freq, now + p.delay);
      osc.frequency.exponentialRampToValueAtTime(p.freq * 0.97, now + p.delay + p.dur);

      gain.gain.setValueAtTime(0.0001, now + p.delay);
      gain.gain.linearRampToValueAtTime(p.amp, now + p.delay + 0.004);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + p.delay + p.dur);

      osc.connect(gain);
      gain.connect(this.masterGain);
      osc.start(now + p.delay);
      osc.stop(now + p.delay + p.dur + 0.02);
    }
  }

  playDoorLocked(): void {
    const ctx = this.ensureContext();
    if (!ctx || !this.masterGain || this.muted) return;
    const now = ctx.currentTime;

    // Double brass handle rattle + dull wooden deadbolt thud
    const rattle = (offset: number): void => {
      const thud = ctx.createOscillator();
      const tGain = ctx.createGain();
      thud.type = 'triangle';
      thud.frequency.setValueAtTime(145, now + offset);
      thud.frequency.exponentialRampToValueAtTime(52, now + offset + 0.08);
      tGain.gain.setValueAtTime(0.0001, now + offset);
      tGain.gain.linearRampToValueAtTime(0.22, now + offset + 0.006);
      tGain.gain.exponentialRampToValueAtTime(0.0001, now + offset + 0.095);
      thud.connect(tGain);
      tGain.connect(this.masterGain!);
      thud.start(now + offset);
      thud.stop(now + offset + 0.11);

      const clank = ctx.createOscillator();
      const cGain = ctx.createGain();
      clank.type = 'sine';
      clank.frequency.setValueAtTime(1320, now + offset + 0.01);
      clank.frequency.exponentialRampToValueAtTime(860, now + offset + 0.06);
      cGain.gain.setValueAtTime(0.0001, now + offset + 0.01);
      cGain.gain.linearRampToValueAtTime(0.11, now + offset + 0.015);
      cGain.gain.exponentialRampToValueAtTime(0.0001, now + offset + 0.075);
      clank.connect(cGain);
      cGain.connect(this.masterGain!);
      clank.start(now + offset + 0.01);
      clank.stop(now + offset + 0.09);
    };

    rattle(0);
    rattle(0.19);
  }

  playDoorUnlockOpen(): void {
    const ctx = this.ensureContext();
    if (!ctx || !this.masterGain || !this.noiseBuffer || this.muted) return;
    const now = ctx.currentTime;

    // 1. Key turn metallic click
    const keyTurn = ctx.createOscillator();
    const kGain = ctx.createGain();
    keyTurn.type = 'sine';
    keyTurn.frequency.setValueAtTime(2450, now);
    keyTurn.frequency.exponentialRampToValueAtTime(1750, now + 0.09);
    kGain.gain.setValueAtTime(0.0001, now);
    kGain.gain.linearRampToValueAtTime(0.16, now + 0.005);
    kGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.11);
    keyTurn.connect(kGain);
    kGain.connect(this.masterGain);
    keyTurn.start(now);
    keyTurn.stop(now + 0.12);

    // 2. Heavy deadbolt clunk
    const bolt = ctx.createOscillator();
    const bGain = ctx.createGain();
    bolt.type = 'triangle';
    bolt.frequency.setValueAtTime(185, now + 0.18);
    bolt.frequency.exponentialRampToValueAtTime(58, now + 0.29);
    bGain.gain.setValueAtTime(0.0001, now + 0.18);
    bGain.gain.linearRampToValueAtTime(0.28, now + 0.188);
    bGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.31);
    bolt.connect(bGain);
    bGain.connect(this.masterGain);
    bolt.start(now + 0.18);
    bolt.stop(now + 0.33);

    // 3. Slow eerie wooden hinge creak
    const creak = ctx.createOscillator();
    const creakFilter = ctx.createBiquadFilter();
    const cGain = ctx.createGain();
    creak.type = 'sawtooth';
    creak.frequency.setValueAtTime(310, now + 0.38);
    creak.frequency.linearRampToValueAtTime(420, now + 0.72);
    creak.frequency.linearRampToValueAtTime(265, now + 1.15);

    creakFilter.type = 'bandpass';
    creakFilter.frequency.value = 620;
    creakFilter.Q.value = 5.5;

    cGain.gain.setValueAtTime(0.0001, now + 0.38);
    cGain.gain.linearRampToValueAtTime(0.08, now + 0.52);
    cGain.gain.linearRampToValueAtTime(0.055, now + 0.95);
    cGain.gain.exponentialRampToValueAtTime(0.0001, now + 1.25);

    creak.connect(creakFilter);
    creakFilter.connect(cGain);
    cGain.connect(this.masterGain);
    creak.start(now + 0.38);
    creak.stop(now + 1.28);
  }

  /**
   * Short dry bakelite receiver pickup click + dull muted dead-line silence/tap.
   */
  playPhoneDeadTone(): void {
    const ctx = this.ensureContext();
    if (!ctx || !this.masterGain || !this.noiseBuffer || this.muted) return;
    const now = ctx.currentTime;

    // 1. Bakelite handset lift click (two sharp plastic impulses)
    const plasticClick = (offset: number, freq: number, amp: number): void => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(freq, now + offset);
      osc.frequency.exponentialRampToValueAtTime(freq * 0.28, now + offset + 0.025);
      gain.gain.setValueAtTime(0.0001, now + offset);
      gain.gain.linearRampToValueAtTime(amp, now + offset + 0.003);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + offset + 0.032);
      osc.connect(gain);
      gain.connect(this.masterGain!);
      osc.start(now + offset);
      osc.stop(now + offset + 0.04);
    };

    plasticClick(0.0, 1450, 0.17);
    plasticClick(0.055, 980, 0.13);

    // 2. Brief faint dead-line hiss + hollow switch-hook tap
    const hiss = ctx.createBufferSource();
    hiss.buffer = this.noiseBuffer;
    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.value = 1100;
    bp.Q.value = 2.0;
    const hGain = ctx.createGain();
    hGain.gain.setValueAtTime(0.0001, now + 0.08);
    hGain.gain.linearRampToValueAtTime(0.04, now + 0.14);
    hGain.gain.setValueAtTime(0.035, now + 0.42);
    hGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.56);
    hiss.connect(bp);
    bp.connect(hGain);
    hGain.connect(this.masterGain);
    hiss.start(now + 0.08, 0.4, 0.50);

    plasticClick(0.46, 620, 0.11);
  }

  /**
   * Suspenseful muffled footsteps approaching outside the frosted door, pausing 1.5s, then leaving.
   */
  playHallwayFootsteps(): void {
    const ctx = this.ensureContext();
    if (!ctx || !this.masterGain || !this.noiseBuffer || this.muted) return;

    const scheduleStep = (delaySec: number, vol: number): void => {
      window.setTimeout(() => {
        if (this.muted || !this.ctx || !this.masterGain) return;
        const now = this.ctx.currentTime;
        const osc = this.ctx.createOscillator();
        const lp = this.ctx.createBiquadFilter();
        const gain = this.ctx.createGain();
        osc.type = 'sine';
        osc.frequency.setValueAtTime(76 + Math.random() * 10, now);
        osc.frequency.exponentialRampToValueAtTime(32, now + 0.11);

        lp.type = 'lowpass';
        lp.frequency.value = 220;

        gain.gain.setValueAtTime(0.0001, now);
        gain.gain.linearRampToValueAtTime(vol, now + 0.01);
        gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.13);

        osc.connect(lp);
        lp.connect(gain);
        gain.connect(this.masterGain);
        osc.start(now);
        osc.stop(now + 0.14);
      }, delaySec * 1000);
    };

    // Approaching (getting louder)
    scheduleStep(0.0, 0.08);
    scheduleStep(0.58, 0.12);
    scheduleStep(1.15, 0.17);
    scheduleStep(1.72, 0.21);
    // 1.5s pause outside the frosted glass...
    // Walking away (fading out)
    scheduleStep(3.35, 0.19);
    scheduleStep(3.92, 0.14);
    scheduleStep(4.50, 0.09);
    scheduleStep(5.10, 0.05);
  }

  /**
   * Authentic 1970s dual-tone mechanical telephone bell (440Hz + 480Hz AM-modulated at 20Hz).
   * 2.0s ring / 2.2s silence repeating until stopped.
   */
  playPhoneRing(muffled = false): void {
    const ctx = this.ensureContext();
    if (!ctx || !this.masterGain) return;
    this.stopPhoneRing();
    this.phoneRinging = true;

    this.phoneMasterGain = ctx.createGain();
    this.phoneMasterGain.gain.value = muffled ? 0.42 : 0.92;
    this.phoneMasterGain.connect(this.masterGain);

    const triggerRingBurst = (): void => {
      if (!this.phoneRinging || !this.ctx || !this.phoneMasterGain) return;
      const now = this.ctx.currentTime;
      const dur = 1.95;

      const oscA = this.ctx.createOscillator();
      const oscB = this.ctx.createOscillator();
      const oscHarm = this.ctx.createOscillator();
      oscA.type = 'sine';
      oscB.type = 'sine';
      oscHarm.type = 'triangle';
      oscA.frequency.value = 440;
      oscB.frequency.value = 480;
      oscHarm.frequency.value = 1360; // brass bell overtone

      // 20 Hz mechanical hammer clapper AM modulation
      const lfo = this.ctx.createOscillator();
      lfo.type = 'sine';
      lfo.frequency.value = 20;

      const lfoScale = this.ctx.createGain();
      lfoScale.gain.value = 0.45;
      const amGain = this.ctx.createGain();
      amGain.gain.value = 0.55;
      lfo.connect(lfoScale);
      lfoScale.connect(amGain.gain);

      const env = this.ctx.createGain();
      env.gain.setValueAtTime(0.0001, now);
      env.gain.linearRampToValueAtTime(0.18, now + 0.03);
      env.gain.setValueAtTime(0.18, now + dur - 0.06);
      env.gain.exponentialRampToValueAtTime(0.0001, now + dur);

      const bp = this.ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.value = 920;
      bp.Q.value = 1.1;

      const harmGain = this.ctx.createGain();
      harmGain.gain.value = 0.28;

      oscA.connect(amGain);
      oscB.connect(amGain);
      oscHarm.connect(harmGain);
      harmGain.connect(amGain);

      amGain.connect(bp);
      bp.connect(env);
      env.connect(this.phoneMasterGain);

      oscA.start(now);
      oscB.start(now);
      oscHarm.start(now);
      lfo.start(now);
      oscA.stop(now + dur + 0.05);
      oscB.stop(now + dur + 0.05);
      oscHarm.stop(now + dur + 0.05);
      lfo.stop(now + dur + 0.05);
    };

    triggerRingBurst();
    this.phoneRingTimer = window.setInterval(triggerRingBurst, 4200);
  }

  fadePhoneRing(durationSec = 2.0): void {
    if (!this.phoneMasterGain || !this.ctx) return;
    const now = this.ctx.currentTime;
    this.phoneMasterGain.gain.cancelScheduledValues(now);
    this.phoneMasterGain.gain.setValueAtTime(this.phoneMasterGain.gain.value, now);
    this.phoneMasterGain.gain.linearRampToValueAtTime(0.0001, now + durationSec);
    window.setTimeout(() => this.stopPhoneRing(), Math.round(durationSec * 1000) + 120);
  }

  stopPhoneRing(): void {
    this.phoneRinging = false;
    if (this.phoneRingTimer !== null) {
      window.clearInterval(this.phoneRingTimer);
      this.phoneRingTimer = null;
    }
    if (this.phoneMasterGain) {
      try {
        this.phoneMasterGain.disconnect();
      } catch {
        // ignore already disconnected
      }
      this.phoneMasterGain = null;
    }
  }

  dispose(): void {
    this.stopPhoneRing();
    if (this.clockInterval !== null) {
      window.clearInterval(this.clockInterval);
      this.clockInterval = null;
    }
    if (this.ctx) {
      void this.ctx.close().catch(() => {});
      this.ctx = null;
    }
  }
}
