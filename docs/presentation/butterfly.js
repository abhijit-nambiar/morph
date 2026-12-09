// Particle butterfly canvas — adapted from studio-web/src/components/ParticleButterfly.tsx
(function initMorphButterfly() {
  const canvas = document.getElementById("butterfly-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  function seededRandom(seed) {
    let s = seed >>> 0;
    return () => {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
  }

  function forewingBoundary(u) {
    const theta = -1.18 + u * 1.36;
    const envelope = Math.pow(Math.sin(u * Math.PI), 0.42);
    const apexBoost = 1 + 0.38 * Math.exp(-Math.pow((u - 0.32) / 0.24, 2));
    const scallop = 1 + 0.045 * Math.sin(u * Math.PI * 9) * envelope;
    const r = 1.32 * envelope * apexBoost * scallop;
    return [Math.cos(theta) * r + 0.04, Math.sin(theta) * r - 0.06];
  }

  function hindwingBoundary(u) {
    const theta = 0.08 + u * 1.3;
    const envelope = Math.pow(Math.sin(u * Math.PI), 0.45);
    const lobe = 1 + 0.16 * Math.exp(-Math.pow((u - 0.45) / 0.3, 2));
    const scallop = 1 + 0.055 * Math.sin(u * Math.PI * 7) * envelope;
    const r = 1.02 * envelope * lobe * scallop;
    return [Math.cos(theta) * r + 0.02, Math.sin(theta) * r + 0.06];
  }

  function buildParticles() {
    const rand = seededRandom(20261209);
    const particles = [];
    const tilt = -0.32;
    const cosT = Math.cos(tilt);
    const sinT = Math.sin(tilt);

    const push = (x, y, size, alpha) => {
      const px = (x * cosT - y * sinT) * 0.52;
      const py = (x * sinT + y * cosT) * 0.52;
      particles.push({
        tx: px,
        ty: py,
        size,
        alpha: Math.max(0.05, Math.min(1, alpha)),
        phase: rand() * Math.PI * 2,
      });
    };

    for (const side of [-1, 1]) {
      const isRight = side === 1;
      const xStretch = isRight ? 1.08 : 0.86;
      const yStretch = isRight ? 1.0 : 0.95;

      const fillWing = (boundary, count, isFore) => {
        for (let i = 0; i < count; i++) {
          const u = rand();
          const [bx, by] = boundary(u);
          const mode = rand();
          let r, size, alpha, jitter;
          if (mode < 0.25) {
            r = 0.91 + rand() * 0.1;
            size = isRight ? 0.65 + rand() * 1.1 : 0.6 + rand() * 0.9;
            alpha = isRight ? 0.48 + rand() * 0.42 : 0.2 + rand() * 0.3;
            jitter = isRight ? 0.015 : 0.045;
          } else if (mode < 0.54) {
            const veins = isFore ? 9 : 6;
            const vu = (Math.floor(rand() * veins) + 0.5) / veins + (rand() - 0.5) * 0.025;
            const [vx, vy] = boundary(Math.max(0.02, Math.min(0.98, vu)));
            r = 0.12 + Math.pow(rand(), 0.72) * 0.87;
            push(
              side * vx * r * xStretch + (rand() - 0.5) * (isRight ? 0.022 : 0.06),
              vy * r * yStretch + (rand() - 0.5) * (isRight ? 0.022 : 0.06),
              isRight ? 0.55 + rand() * 0.95 : 0.6 + rand() * 0.85,
              isRight ? 0.3 + 0.46 * r : 0.14 + 0.24 * r
            );
            continue;
          } else if (mode < 0.86) {
            const band = Math.floor(rand() * 5) / 5;
            r = 0.18 + band * 0.72 + rand() * 0.12;
            size = isRight ? 0.45 + rand() * 0.9 : 0.5 + rand() * 0.85;
            const wave = 0.6 + 0.4 * Math.sin(u * 26 + r * 14);
            alpha = (isRight ? 0.18 + 0.42 * wave : 0.09 + 0.2 * wave) * (0.45 + 0.55 * r);
            jitter = isRight ? 0.025 : 0.07;
          } else {
            r = 1.02 + Math.pow(rand(), 1.7) * (isRight ? 0.42 : 0.26);
            size = 0.4 + rand() * 0.8;
            const fade = Math.max(0, 1 - (r - 1.02) / (isRight ? 0.44 : 0.28));
            alpha = (isRight ? 0.46 : 0.2) * fade;
            jitter = isRight ? 0.035 : 0.06;
          }
          push(
            side * bx * r * xStretch + (rand() - 0.5) * jitter,
            by * r * yStretch + (rand() - 0.5) * jitter,
            size,
            alpha
          );
        }
      };

      fillWing(forewingBoundary, isRight ? 2600 : 1700, true);
      fillWing(hindwingBoundary, isRight ? 1400 : 900, false);
    }

    // Body + antennae
    for (let i = 0; i < 240; i++) {
      const t = rand();
      const y = -0.34 + t * 0.78;
      const w = 0.032 * Math.sin(t * Math.PI) + 0.008;
      push((rand() - 0.5) * 2 * w, y, 0.7 + rand() * 0.9, 0.45 + rand() * 0.45);
    }
    for (const side of [-1, 1]) {
      for (let i = 0; i < 60; i++) {
        const t = i / 59;
        const x = side * (0.015 + Math.pow(t, 1.35) * 0.28);
        const y = -0.34 - t * 0.34 - Math.sin(t * Math.PI) * 0.05;
        push(x, y, 0.65 + t * 0.5, 0.35 + 0.45 * t);
      }
    }
    return particles;
  }

  const particles = buildParticles();

  function draw(t) {
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(1, Math.round(rect.width));
    const h = Math.max(1, Math.round(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const cx = w * 0.5;
    const cy = h * 0.5;
    const scale = Math.min(w, h) * 0.68;

    for (let i = 0; i < particles.length; i++) {
      const p = particles[i];
      const breathe = 1 + 0.012 * Math.sin(t * 0.0012 + p.phase);
      const x = cx + p.tx * scale * breathe;
      const y = cy + p.ty * scale * breathe;
      ctx.fillStyle = `rgba(232, 238, 248, ${p.alpha.toFixed(3)})`;
      ctx.fillRect(x, y, p.size, p.size);
    }
    requestAnimationFrame(draw);
  }

  requestAnimationFrame(draw);
})();
