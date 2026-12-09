import { useEffect, useRef } from "react";

interface Particle {
  sx: number;
  sy: number;
  tx: number;
  ty: number;
  size: number;
  alpha: number;
  phase: number;
  drift: number;
  delay: number;
}

interface ParticleButterflyProps {
  animate: boolean;
  onSettled: () => void;
}

function seededRandom(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

/**
 * Polar-fan forewing and hindwing silhouettes for one side (right wing, x >= 0).
 * Sweeping `u` in [0, 1] spans the full angular fan of each wing so the interior
 * fills a broad, unmistakable butterfly wing rather than a narrow blade.
 */
function forewingBoundary(u: number): [number, number] {
  // Angle from leading edge (-1.18 rad, up-right) across broad outer edge to trailing edge (+0.18 rad)
  const theta = -1.18 + u * 1.36;
  const envelope = Math.pow(Math.sin(u * Math.PI), 0.42);
  // Broad apex near u=0.32, full outer margin through u=0.78
  const apexBoost = 1 + 0.38 * Math.exp(-Math.pow((u - 0.32) / 0.24, 2));
  const scallop = 1 + 0.045 * Math.sin(u * Math.PI * 9) * envelope;
  const r = 1.32 * envelope * apexBoost * scallop;
  return [Math.cos(theta) * r + 0.04, Math.sin(theta) * r - 0.06];
}

function hindwingBoundary(u: number): [number, number] {
  // Angle from upper hindwing edge (+0.08 rad) down to lower scalloped margin (+1.38 rad)
  const theta = 0.08 + u * 1.3;
  const envelope = Math.pow(Math.sin(u * Math.PI), 0.45);
  const lobe = 1 + 0.16 * Math.exp(-Math.pow((u - 0.45) / 0.3, 2));
  const scallop = 1 + 0.055 * Math.sin(u * Math.PI * 7) * envelope;
  const r = 1.02 * envelope * lobe * scallop;
  return [Math.cos(theta) * r + 0.02, Math.sin(theta) * r + 0.06];
}

function buildParticles(): Particle[] {
  const rand = seededRandom(20261209);
  const particles: Particle[] = [];

  // Gentle upward-right tilt matching the reference composition
  const tilt = -0.32;
  const cosT = Math.cos(tilt);
  const sinT = Math.sin(tilt);

  const project = (x: number, y: number) => ({
    px: (x * cosT - y * sinT) * 0.52,
    py: (x * sinT + y * cosT) * 0.52,
  });

  const pushParticle = (
    x: number,
    y: number,
    size: number,
    alpha: number,
    drift = 0.7
  ) => {
    const { px, py } = project(x, y);
    const angle = rand() * Math.PI * 2;
    const spread = 0.35 + rand() * 0.85;
    particles.push({
      sx: px + Math.cos(angle) * spread,
      sy: py + Math.sin(angle) * spread * 0.75,
      tx: px,
      ty: py,
      size,
      alpha: Math.max(0.05, Math.min(1, alpha)),
      phase: rand() * Math.PI * 2,
      drift,
      delay: rand() * 0.16,
    });
  };

  // Build both wings; right wing is crisp and detailed with silver scales + halo,
  // left wing is softly foreshortened and ethereal.
  for (const side of [-1, 1] as const) {
    const isRight = side === 1;
    const xStretch = isRight ? 1.08 : 0.86;
    const yStretch = isRight ? 1.0 : 0.95;
    const foreCount = isRight ? 5200 : 3400;
    const hindCount = isRight ? 2800 : 1800;

    const fillWing = (
      boundary: (u: number) => [number, number],
      count: number,
      isFore: boolean
    ) => {
      for (let i = 0; i < count; i++) {
        const u = rand();
        const [bx, by] = boundary(u);
        const mode = rand();

        let r: number;
        let size: number;
        let alpha: number;
        let jitter: number;

        if (mode < 0.24) {
          // Luminous outer scalloped margin
          r = 0.91 + rand() * 0.1;
          size = isRight ? 0.65 + rand() * 1.15 : 0.6 + rand() * 0.95;
          alpha = isRight ? 0.52 + rand() * 0.48 : 0.22 + rand() * 0.34;
          jitter = isRight ? 0.015 : 0.045;
        } else if (mode < 0.52) {
          // Radial veins & feather-like scale ridges
          const veinIndex = Math.floor(rand() * (isFore ? 9 : 6));
          const vu = (veinIndex + 0.5) / (isFore ? 9 : 6) + (rand() - 0.5) * 0.025;
          const [vx, vy] = boundary(Math.max(0.02, Math.min(0.98, vu)));
          r = 0.12 + Math.pow(rand(), 0.72) * 0.87;
          const x = side * vx * r * xStretch + (rand() - 0.5) * (isRight ? 0.022 : 0.06);
          const y = vy * r * yStretch + (rand() - 0.5) * (isRight ? 0.022 : 0.06);
          const a = isRight ? 0.34 + 0.52 * r : 0.16 + 0.28 * r;
          pushParticle(x, y, isRight ? 0.55 + rand() * 1.0 : 0.6 + rand() * 0.95, a, 0.6);
          continue;
        } else if (mode < 0.86) {
          // Layered interior scale bands
          const band = Math.floor(rand() * 5) / 5;
          r = 0.18 + band * 0.72 + rand() * 0.12;
          size = isRight ? 0.45 + rand() * 0.95 : 0.55 + rand() * 0.9;
          // Subtle silver-scale luminance modulation
          const wave = 0.6 + 0.4 * Math.sin(u * 26 + r * 14);
          alpha = (isRight ? 0.2 + 0.46 * wave : 0.1 + 0.22 * wave) * (0.45 + 0.55 * r);
          jitter = isRight ? 0.025 : 0.07;
        } else {
          // Fine silver particle dust streaming off wingtips
          r = 1.02 + Math.pow(rand(), 1.7) * (isRight ? 0.42 : 0.26);
          size = 0.4 + rand() * 0.85;
          const fade = Math.max(0, 1 - (r - 1.02) / (isRight ? 0.44 : 0.28));
          alpha = (isRight ? 0.52 : 0.22) * fade;
          jitter = isRight ? 0.035 : 0.06;
        }

        const x = side * bx * r * xStretch + (rand() - 0.5) * jitter;
        const y = by * r * yStretch + (rand() - 0.5) * jitter;
        pushParticle(x, y, size, alpha, r > 1 ? 1.3 : 0.55);
      }
    };

    fillWing(forewingBoundary, foreCount, true);
    fillWing(hindwingBoundary, hindCount, false);
  }

  // Body (head, thorax, slender abdomen)
  for (let i = 0; i < 240; i++) {
    const u = rand();
    const y = -0.34 + u * 0.95;
    const widthProfile = u < 0.25 ? 0.055 : 0.065 * (1 - (u - 0.25) * 0.72);
    const x = (rand() - 0.5) * widthProfile * 2;
    pushParticle(x, y, 0.7 + rand() * 1.1, 0.55 + rand() * 0.45, 0.25);
  }

  // Delicate curved antennae with clubbed tips
  for (const side of [-1, 1] as const) {
    for (let i = 0; i < 65; i++) {
      const a = i / 64;
      const x = side * (0.02 + Math.pow(a, 1.3) * 0.34);
      const y = -0.32 - a * 0.58 - Math.sin(a * Math.PI) * 0.04;
      const isTip = a > 0.92;
      pushParticle(x, y, isTip ? 1.25 : 0.58, isTip ? 0.9 : 0.45 + a * 0.4, 0.35);
    }
  }

  return particles;
}

const PARTICLES = buildParticles();
const GATHER_MS = 960;

export function ParticleButterfly({ animate, onSettled }: ParticleButterflyProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const settledRef = useRef(!animate);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const shouldAnimate = animate && !reducedMotion;
    settledRef.current = !shouldAnimate;

    if (!shouldAnimate) {
      onSettled();
    }

    let rafId = 0;
    const startTime = performance.now();
    let width = 0;
    let height = 0;

    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = Math.max(1, rect.width);
      height = Math.max(1, rect.height);
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(canvas);

    const draw = (now: number) => {
      const elapsed = now - startTime;
      const rawT = settledRef.current ? 1 : Math.min(1, elapsed / GATHER_MS);

      if (!settledRef.current && rawT >= 1) {
        settledRef.current = true;
        onSettled();
      }

      ctx.clearRect(0, 0, width, height);

      const cx = width * 0.5;
      const cy = height * 0.5;
      const scale = Math.min(width * 0.36, height * 0.8);
      const sizeScale = Math.max(1, Math.min(1.7, scale / 300));
      const shimmerT = reducedMotion ? 0 : now * 0.001;

      for (let i = 0; i < PARTICLES.length; i++) {
        const p = PARTICLES[i];
        const localT = settledRef.current
          ? 1
          : Math.max(0, Math.min(1, (rawT - p.delay) / (1 - p.delay)));
        const ease = 1 - Math.pow(1 - localT, 4);

        const nx = p.sx + (p.tx - p.sx) * ease;
        const ny = p.sy + (p.ty - p.sy) * ease;

        const breath =
          settledRef.current && !reducedMotion
            ? Math.sin(shimmerT + p.phase) * p.drift * 0.45
            : 0;

        const x = cx + nx * scale + breath;
        const y = cy + ny * scale + breath * 0.55;
        const twinkle =
          settledRef.current && !reducedMotion
            ? 0.88 + 0.12 * Math.sin(shimmerT * 1.4 + p.phase)
            : 0.35 + 0.65 * ease;

        const a = p.alpha * twinkle * 0.72;
        ctx.fillStyle = `rgba(235, 239, 245, ${a.toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(x, y, p.size * sizeScale, 0, Math.PI * 2);
        ctx.fill();
      }

      if (!reducedMotion) {
        rafId = requestAnimationFrame(draw);
      }
    };

    if (reducedMotion) {
      draw(startTime + GATHER_MS);
    } else {
      rafId = requestAnimationFrame(draw);
    }

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
    };
  }, [animate, onSettled]);

  return (
    <div className="butterfly-stage" aria-hidden="true">
      <canvas ref={canvasRef} className="butterfly-canvas" />
    </div>
  );
}
