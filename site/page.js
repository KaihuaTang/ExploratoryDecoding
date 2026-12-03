/* A schematic 4D ribbon with two parallel rulings for the role analogy. */
(() => {
  const canvas = document.getElementById("surface");
  const slider = document.getElementById("gamma");
  const output = document.getElementById("gamma-value");
  const motion = document.getElementById("surface-motion");
  const ctx = canvas.getContext("2d");
  const TAU = 2 * Math.PI;

  function ribbon(t, v) {
    const r = 1 + 0.13 * Math.sin(3 * t + 0.3) + 0.34 * v * Math.cos(t - 0.4);
    return {
      x: r * Math.cos(t),
      y: 0.4 * Math.sin(2 * t + 0.32) + 0.14 * Math.cos(3 * t)
        + 0.49 * v * Math.sin(t - 0.4) + 0.095 * v * v * Math.cos(2 * t),
      z: r * Math.sin(t),
      w: 0.45 * Math.sin(2 * t - 0.8) + 0.43 * v * Math.cos(t + 0.5) + 0.2 * Math.sin(3 * t + 0.35),
    };
  }

  const slices = 144, rows = 36, bandRows = 6;
  const sourceT = (117 / slices) * TAU, anchorT = (46 / slices) * TAU;
  const sourceHigh = ribbon(sourceT, 1), sourceLow = ribbon(sourceT, -1);
  const anchorHigh = ribbon(anchorT, 1), anchorLow = ribbon(anchorT, -1);
  const axes = ["x", "y", "z", "w"];
  const laneSlope = {};
  for (const axis of axes) {
    laneSlope[axis] = (anchorHigh[axis] - anchorLow[axis] + sourceLow[axis] - sourceHigh[axis]) / 4;
  }

  function surface(t, v) {
    const p = ribbon(t, v);
    // These two cross-sections already run in opposite 4D directions. Match
    // their slopes locally, keeping the long strands and folds free to curve.
    const sourceDistance = Math.abs(t - sourceT), anchorDistance = Math.abs(t - anchorT);
    const distance = Math.min(sourceDistance, anchorDistance) / 0.26;
    if (distance < 1) {
      const blend = (1 - distance * distance) ** 2;
      const sign = sourceDistance < anchorDistance ? -1 : 1;
      const low = ribbon(t, -1), high = ribbon(t, 1);
      for (const axis of axes) {
        const ruled = (low[axis] + high[axis]) / 2 + sign * v * laneSlope[axis];
        p[axis] += blend * (ruled - p[axis]);
      }
    }
    p.sx = p.sy = p.depth = 0;
    return p;
  }

  const grid = Array.from({ length: slices }, (_, i) =>
    Array.from({ length: rows + 1 }, (_, j) => surface((TAU * i) / slices, (2 * j) / rows - 1)),
  );
  // Depth-sort small bands. Each shares a fill and one path for six wire segments.
  const bands = [];
  for (let i = 0; i < slices; i++) {
    const t = (i / slices) * TAU;
    const a = grid[i], b = grid[(i + 1) % slices];
    for (let j = 0; j < rows; j += bandRows) {
      const end = j + bandRows;
      const center = a[j + bandRows / 2];
      const light = Math.max(0, Math.min(1, (0.9 * center.z - 0.42 * center.y + 1.2) / 2.5));
      const crest = (Math.sin(1.65 * t + (j / rows) * 2.8) + 1) / 2;
      const tint = Math.round(90 * crest);
      bands.push({
        a, b, j, end, center, depth: 0,
        fill: `rgb(${Math.round(5 + 14 * light)},${Math.round(22 + 31 * light + 11 * crest)},${Math.round(19 + 16 * light + 11 * (1 - crest))})`,
        wire: `rgba(${67 + tint},${Math.round(197 + 47 * light)},${167 - tint},${0.29 + light * 0.41 + crest * 0.13})`,
        cross: i % 4 === 0 ? `rgba(131,222,173,${0.12 + light * 0.22})` : null,
      });
    }
  }

  const extent = 8 / 9;
  const ui = surface(sourceT, extent), uj = surface(sourceT, -extent);
  const anchor = surface(anchorT, -extent), target = { ...anchor };
  const marks = { source: ui, destination: uj, anchor, target };
  const sourceColor = "#96e4d9", transferColor = "#c8ff86";
  const roles = [
    { name: "Teaching assistant", icon: "📝" },
    { name: "Teacher", icon: "🧑‍🏫" },
    { name: "Headmaster", icon: "🏫" },
    { name: "Parent", icon: "👪" },
  ];
  const points = [...grid.flat(), ui, uj, anchor, target];
  let annotations, conceptPoints;
  let width, height, scale, xScale;

  function setGamma() {
    const gamma = slider.valueAsNumber;
    const role = roles[Math.round((gamma - Number(slider.min)) / Number(slider.step))];
    for (const axis of axes) {
      target[axis] = anchor[axis] + gamma * (uj[axis] - ui[axis]);
    }
    const text = gamma.toFixed(2);
    output.value = text;
    slider.setAttribute("aria-valuetext", `${text}, ${role.name}`);
    const fraction = (gamma - Number(slider.min)) / (Number(slider.max) - Number(slider.min));
    slider.style.setProperty("--progress", `${fraction * 100}%`);
    annotations.setRole(role);
    refresh();
  }

  function resize() {
    ({ width, height } = canvas.getBoundingClientRect());
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    scale = Math.min(width / 2.86, height / 2.48);
    xScale = Math.min(width / 2.86, scale * 1.22);
    annotations.resize();
    refresh();
  }

  function drawArrow(start, end, color, transferred, seconds) {
    const dx = end.sx - start.sx, dy = end.sy - start.sy;
    const length = Math.hypot(dx, dy);
    if (length < 9) return;
    ctx.save();
    ctx.translate(start.sx, start.sy);
    ctx.rotate(Math.atan2(dy, dx));
    const to = length - (transferred ? 6.4 : 4.8);
    const head = Math.min(7, (to - 4) / 2);
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(4, 0);
    ctx.lineTo(to, 0);
    ctx.strokeStyle = "#09241e";
    ctx.lineWidth = 3.5;
    ctx.stroke();
    ctx.lineWidth = transferred ? 1.8 : 1.35;
    ctx.strokeStyle = color;
    if (transferred) ctx.setLineDash([4, 3]);
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(to + 0.4, 0);
    ctx.lineTo(to - head, -head * 0.5);
    ctx.lineTo(to - head, head * 0.5);
    ctx.closePath();
    ctx.fill();
    // Traveling highlights run in the same phase to reveal the shared direction.
    if (length > 24) {
      const phase = (seconds * 0.35 + 0.3) % 1;
      ctx.globalAlpha = 0.7 * Math.sin(Math.PI * phase);
      ctx.shadowColor = color;
      ctx.shadowBlur = 5;
      ctx.beginPath();
      ctx.arc(5 + phase * (to - head - 5), 0, 2, 0, TAU);
      ctx.fill();
    }
    ctx.restore();
  }

  function marker(point, color, active = false) {
    ctx.beginPath();
    ctx.arc(point.sx, point.sy, active ? 4.6 : 3.4, 0, TAU);
    ctx.fillStyle = active ? color : "#0a211d";
    ctx.fill();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = active ? "#f3ffe7" : color;
    ctx.stroke();
    if (active) {
      ctx.beginPath();
      ctx.arc(point.sx, point.sy, 8, 0, TAU);
      ctx.strokeStyle = "rgba(200,255,134,0.42)";
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  }

  function draw(seconds) {
    if (!width || !height) return;
    const tilt = Math.sin(seconds * 0.26);
    const ax = 0.52 * Math.sin(seconds * 0.20);
    const ay = 0.32 * tilt;
    const az = -0.5 * tilt + 0.05 * Math.sin(seconds * 0.16);
    const cx = Math.cos(ax), sx = Math.sin(ax);
    const cy = Math.cos(ay), sy = Math.sin(ay);
    const cz = Math.cos(az), sz = Math.sin(az);
    let top = Infinity, bottom = -Infinity;
    for (const p of points) {
      const x = cx * p.x - sx * p.w, w1 = sx * p.x + cx * p.w;
      const y = cy * p.y - sy * w1, w2 = sy * p.y + cy * w1;
      const z = cz * p.z - sz * w2;
      const vertical = 0.86 * y + 0.42 * z;
      p.sx = width * 0.49 + (0.98 * x - 0.21 * vertical) * xScale;
      p.sy = height * 0.49 - (0.98 * vertical + 0.21 * x) * scale;
      p.depth = 0.9 * z - 0.42 * y;
      top = Math.min(top, p.sy);
      bottom = Math.max(bottom, p.sy);
    }
    const padding = Math.min(height * 0.035, Math.max(0, (height - (bottom - top)) / 2));
    const dy = Math.max(padding - top, Math.min(0, height - padding - bottom));
    if (dy) {
      for (const p of points) p.sy += dy;
    }
    ctx.clearRect(0, 0, width, height);
    for (const band of bands) band.depth = band.center.depth;
    bands.sort((a, b) => a.depth - b.depth);
    ctx.lineWidth = Math.max(0.66, Math.min(1.0, scale / 205));
    for (const { a, b, j, end, fill, wire, cross } of bands) {
      ctx.beginPath();
      ctx.moveTo(a[j].sx, a[j].sy);
      ctx.lineTo(b[j].sx, b[j].sy);
      ctx.lineTo(b[end].sx, b[end].sy);
      ctx.lineTo(a[end].sx, a[end].sy);
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.beginPath();
      for (let k = j; k < end; k++) {
        ctx.moveTo(a[k].sx, a[k].sy);
        ctx.lineTo(b[k].sx, b[k].sy);
      }
      if (end === rows) {
        ctx.moveTo(a[end].sx, a[end].sy);
        ctx.lineTo(b[end].sx, b[end].sy);
      }
      ctx.strokeStyle = wire;
      ctx.stroke();
      if (cross) {
        ctx.beginPath();
        ctx.moveTo(a[j].sx, a[j].sy);
        ctx.lineTo(a[end].sx, a[end].sy);
        ctx.strokeStyle = cross;
        ctx.stroke();
      }
    }
    drawArrow(ui, uj, sourceColor, false, seconds);
    drawArrow(anchor, target, transferColor, true, seconds);
    marker(ui, sourceColor);
    marker(uj, sourceColor);
    marker(anchor, transferColor);
    marker(target, transferColor, true);
    annotations.draw(marks, conceptPoints, seconds, playing);
  }

  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  let playing = !reducedMotion.matches;
  let visible = true, frame = 0, lastDraw = null, elapsed = 0;
  function render(now) {
    frame = 0;
    if (!visible || document.hidden) return;
    if (lastDraw === null || now - lastDraw >= 1000 / 30 - 1) {
      if (playing && lastDraw !== null) elapsed += (now - lastDraw) / 1000;
      draw(elapsed);
      lastDraw = now;
    }
    if (playing) schedule();
  }
  function schedule() {
    if (!frame && visible && !document.hidden) frame = requestAnimationFrame(render);
  }
  function refresh() {
    lastDraw = null;
    schedule();
  }
  function setPlaying(value) {
    playing = value;
    motion.toggleAttribute("data-paused", !playing);
    motion.title = playing ? "Pause projection" : "Play projection";
    motion.setAttribute("aria-label", motion.title);
    refresh();
  }
  if (ctx) {
    annotations = window.createConceptAnnotations(document.querySelector(".field"));
    conceptPoints = annotations.concepts.map(({ t, v }) => surface(t, v));
    points.push(...conceptPoints);
    motion.hidden = false;
    setGamma();
    setPlaying(playing);
    motion.addEventListener("click", () => setPlaying(!playing));
    reducedMotion.addEventListener("change", () => setPlaying(!reducedMotion.matches));
    slider.addEventListener("input", setGamma);
    new ResizeObserver(resize).observe(canvas);
    new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      refresh();
    }).observe(canvas);
    document.addEventListener("visibilitychange", refresh);
    document.fonts.ready.then(() => { annotations.resize(); refresh(); });
    resize();
  }
  const copy = document.getElementById("copy-bib"),
    status = document.getElementById("copy-status");
  let resetTimer;
  copy.addEventListener("click", async () => {
    const bib = document.getElementById("bibtex");
    try {
      await navigator.clipboard.writeText(bib.textContent);
      copy.textContent = "Copied";
      status.textContent = "Citation copied to the clipboard.";
    } catch {
      const selection = window.getSelection(),
        range = document.createRange();
      range.selectNodeContents(bib);
      selection.removeAllRanges();
      selection.addRange(range);
      copy.textContent = "Citation selected";
      status.textContent = "Citation selected. Use the copy command.";
    }
    clearTimeout(resetTimer);
    resetTimer = setTimeout(() => {
      copy.textContent = "Copy BibTeX";
    }, 2300);
  });
})();
const navigationMenu = document.getElementById("mobile-menu");
navigationMenu.addEventListener("click", (event) => {
  if (event.target.closest("a")) navigationMenu.open = false;
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && navigationMenu.open) {
    navigationMenu.open = false;
    navigationMenu.querySelector("summary").focus();
  }
});
