/* The hero is a schematic projection. Only the annotated extrapolation depends on gamma. */
(() => {
  const canvas = document.getElementById("surface");
  const slider = document.getElementById("gamma");
  const output = document.getElementById("gamma-value");
  const motion = document.getElementById("surface-motion");
  const ctx = canvas.getContext("2d");
  const TAU = Math.PI * 2;

  function surface(t, v) {
    const r = 1 + 0.13 * Math.sin(3 * t + 0.3) + 0.34 * v * Math.cos(t - 0.4);
    const x = r * Math.cos(t);
    const z = r * Math.sin(t);
    const y =
      0.4 * Math.sin(2 * t + 0.32) +
      0.14 * Math.cos(3 * t) +
      0.49 * v * Math.sin(t - 0.4) +
      0.095 * v * v * Math.cos(2 * t);
    const w = 0.45 * Math.sin(2 * t - 0.8) + 0.43 * v * Math.cos(t + 0.5) + 0.2 * Math.sin(3 * t + 0.35);
    return { x, y, z, w, sx: 0, sy: 0, depth: 0 };
  }

  const slices = 166, rows = 48;
  const grid = Array.from({ length: slices }, (_, i) =>
    Array.from({ length: rows + 1 }, (_, j) => surface((TAU * i) / slices, (2 * j) / rows - 1)),
  );
  const panels = [];
  for (let i = 0; i < slices; i++) {
    const t = (i / slices) * TAU;
    const facing = Math.abs(Math.sin(t - 0.2));
    const next = grid[(i + 1) % slices];
    for (let j = 0; j < rows; j++) {
      const a = grid[i][j], b = next[j], c = next[j + 1], d = grid[i][j + 1];
      const z = (0.9 * (a.z + b.z + c.z + d.z) - 0.42 * (a.y + b.y + c.y + d.y)) / 4;
      const depth = Math.max(0, Math.min(1, (z + 1.2) / 2.5));
      const wave = (Math.sin(2 * t + (j / rows) * 3.2) + 1) / 2;
      const bright = Math.min(1, 0.08 + depth * 0.59 + wave * facing * 0.28);
      panels.push({
        a, b, c, d, z,
        fill: `rgb(${Math.round(5 + 13 * depth)},${Math.round(25 + 46 * depth + 14 * wave)},${Math.round(18 + 28 * depth)})`,
        line: `rgba(${Math.round(55 + 120 * wave)},255,${Math.round(73 + 58 * wave)},${bright})`,
        cross: i % 3 === 0 ? `rgba(110,225,143,${0.07 + 0.24 * depth})` : null,
      });
    }
  }
  const anchor = surface(2.6, 0.77), ui = surface(4.67, -0.28), uj = surface(5.32, 0);
  const points = [...grid.flat(), anchor, ui, uj];
  let width, height, scale, xScale;
  function resize() {
    ({ width, height } = canvas.getBoundingClientRect());
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    scale = Math.min(width / 2.78, height / 2.43);
    xScale = Math.min(width / 2.78, scale * 1.22);
    refresh();
  }

  function draw(seconds) {
    if (!width || !height) return;
    // Rotate the 4D ribbon before projecting it into the original camera.
    // At time zero the fourth coordinate drops out and the original camera view is exact.
    const ax = 0.46 * Math.sin(seconds * 0.25);
    const ay = 0.52 * Math.sin(seconds * 0.32);
    const az = 0.48 * Math.sin(seconds * 0.19);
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
      p.sy = height * 0.465 - (0.98 * vertical + 0.21 * x) * scale;
      p.depth = 0.9 * z - 0.42 * y;
      top = Math.min(top, p.sy);
      bottom = Math.max(bottom, p.sy);
    }
    // Follow the higher or lower fold only when it approaches the edge.
    // Keeping the scale fixed makes distances comparable as the user adjusts gamma.
    const farY = anchor.sy + uj.sy - ui.sy;
    top = Math.min(top, anchor.sy - 21, ui.sy - 21, uj.sy - 21, farY - 21);
    bottom = Math.max(bottom, anchor.sy + 21, farY + 5);
    const padding = Math.min(height * 0.035, Math.max(0, (height - (bottom - top)) / 2));
    const dy = Math.max(padding - top, Math.min(0, height - padding - bottom));
    if (dy) {
      for (const p of points) p.sy += dy;
    }
    ctx.clearRect(0, 0, width, height);
    for (const p of panels) p.z = p.a.depth + p.b.depth + p.c.depth + p.d.depth;
    panels.sort((a, b) => a.z - b.z);
    ctx.lineWidth = Math.max(0.55, Math.min(1.05, scale / 245));
    for (const { a, b, c, d, fill, line, cross } of panels) {
      ctx.fillStyle = fill;
      ctx.beginPath();
      ctx.moveTo(a.sx, a.sy);
      ctx.lineTo(b.sx, b.sy);
      ctx.lineTo(c.sx, c.sy);
      ctx.lineTo(d.sx, d.sy);
      ctx.closePath();
      ctx.fill();
      ctx.strokeStyle = line;
      ctx.beginPath();
      ctx.moveTo(a.sx, a.sy);
      ctx.lineTo(b.sx, b.sy);
      ctx.stroke();
      if (cross) {
        ctx.strokeStyle = cross;
        ctx.beginPath();
        ctx.moveTo(a.sx, a.sy);
        ctx.lineTo(d.sx, d.sy);
        ctx.stroke();
      }
    }

    // The projection is affine, so extrapolating the projected anchors gives
    // exactly the projection of u_a + gamma * (u_j - u_i) in four dimensions.
    const gamma = Number(slider.value);
    const start = [anchor.sx, anchor.sy];
    const end = [anchor.sx + gamma * (uj.sx - ui.sx), anchor.sy + gamma * (uj.sy - ui.sy)];
    function arrow(a, b, dashed) {
      const angle = Math.atan2(b[1] - a[1], b[0] - a[0]);
      ctx.lineWidth = dashed ? 1.4 : 1.1;
      ctx.strokeStyle = dashed ? "#edfff2" : "#b4d1ba";
      ctx.setLineDash(dashed ? [4, 4] : []);
      ctx.beginPath();
      ctx.moveTo(...a);
      ctx.lineTo(...b);
      ctx.stroke();
      ctx.setLineDash([]);
      if (Math.hypot(a[0] - b[0], a[1] - b[1]) < 8) return;
      ctx.beginPath();
      ctx.moveTo(b[0] - 8 * Math.cos(angle - 0.4), b[1] - 8 * Math.sin(angle - 0.4));
      ctx.lineTo(...b);
      ctx.lineTo(b[0] - 8 * Math.cos(angle + 0.4), b[1] - 8 * Math.sin(angle + 0.4));
      ctx.stroke();
    }
    arrow([ui.sx, ui.sy], [uj.sx, uj.sy], false);
    arrow(start, end, true);
    function marker(xy, label, align, highlight = false) {
      const [x, y] = xy;
      ctx.shadowColor = "#101b12";
      ctx.shadowBlur = 5;
      ctx.fillStyle = highlight ? "#adff7c" : "#122219";
      ctx.strokeStyle = "#e8ffe7";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(x, y, highlight ? 4.2 : 3.1, 0, TAU);
      ctx.fill();
      ctx.stroke();
      ctx.shadowBlur = 0;
      ctx.font = "13px 'IBM Plex Mono',monospace";
      ctx.textAlign = align;
      ctx.lineWidth = 3.5;
      const tx = x + (align === "right" ? -7 : 7),
        ty = y + (label === "uₐ" ? 17 : -8);
      ctx.strokeStyle = "#15241c";
      ctx.strokeText(label, tx, ty);
      ctx.fillStyle = "#eefff1";
      ctx.fillText(label, tx, ty);
    }
    marker([ui.sx, ui.sy], "uᵢ", "right");
    marker([uj.sx, uj.sy], "uⱼ", "left");
    marker(start, "uₐ", "right");
    marker(end, "û", "left", true);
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
    motion.hidden = false;
    setPlaying(playing);
    motion.addEventListener("click", () => setPlaying(!playing));
    reducedMotion.addEventListener("change", () => setPlaying(!reducedMotion.matches));
    slider.addEventListener("input", () => {
      output.value = Number(slider.value).toFixed(2);
      if (!playing) refresh();
    });
    new ResizeObserver(resize).observe(canvas);
    new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      refresh();
    }).observe(canvas);
    document.addEventListener("visibilitychange", refresh);
    document.fonts.ready.then(refresh);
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
