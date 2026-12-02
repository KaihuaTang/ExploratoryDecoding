/* The hero is a schematic projection. Only the annotated extrapolation depends on gamma. */
(() => {
  const canvas = document.getElementById("surface");
  const slider = document.getElementById("gamma");
  const output = document.getElementById("gamma-value");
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
    // Orthographic projection with a slight roll so folds remain legible on narrow screens.
    const vertical = 0.86 * y + 0.42 * z;
    return {
      x: x * 0.98 - vertical * 0.21,
      y: vertical * 0.98 + x * 0.21,
      depth: 0.9 * z - 0.42 * y,
    };
  }

  function draw() {
    const { width, height } = canvas.getBoundingClientRect();
    if (!ctx || !width || !height) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    const scale = Math.min(width / 2.78, height / 2.43);
    const xScale = Math.min(width / 2.78, scale * 1.22);
    const project = (p) => [width * 0.49 + p.x * xScale, height * 0.465 - p.y * scale];
    const gamma = Number(slider.value);
    output.value = gamma.toFixed(2);

    // Back-to-front wireframe strips give the folded surface its depth and silhouettes.
    const slices = 166,
      rows = 48,
      panels = [];
    const grid = Array.from({ length: slices + 1 }, (_, i) =>
      Array.from({ length: rows + 1 }, (_, j) => surface((TAU * i) / slices, (2 * j) / rows - 1)),
    );
    for (let i = 0; i < slices; i++) {
      for (let j = 0; j < rows; j++) {
        const corners = [grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]];
        panels.push({ corners, i, j, z: corners.reduce((sum, p) => sum + p.depth, 0) / 4 });
      }
    }
    panels.sort((a, b) => a.z - b.z);
    ctx.lineWidth = Math.max(0.55, Math.min(1.05, scale / 245));
    for (const { corners, i, j, z } of panels) {
      const q = corners.map(project);
      const facing = Math.abs(Math.sin((i / slices) * TAU - 0.2));
      const depth = Math.max(0, Math.min(1, (z + 1.2) / 2.5));
      const wave = (Math.sin((i / slices) * TAU * 2 + (j / rows) * 3.2) + 1) / 2;
      ctx.fillStyle = `rgb(${Math.round(5 + 13 * depth)},${Math.round(25 + 46 * depth + 14 * wave)},${Math.round(18 + 28 * depth)})`;
      ctx.beginPath();
      ctx.moveTo(...q[0]);
      ctx.lineTo(...q[1]);
      ctx.lineTo(...q[2]);
      ctx.lineTo(...q[3]);
      ctx.closePath();
      ctx.fill();
      const bright = Math.min(1, 0.08 + depth * 0.59 + wave * facing * 0.28);
      ctx.strokeStyle = `rgba(${Math.round(55 + 120 * wave)},255,${Math.round(73 + 58 * wave)},${bright})`;
      ctx.beginPath();
      ctx.moveTo(...q[0]);
      ctx.lineTo(...q[1]);
      ctx.stroke();
      if (i % 3 === 0) {
        ctx.strokeStyle = `rgba(110,225,143,${0.07 + 0.24 * depth})`;
        ctx.beginPath();
        ctx.moveTo(...q[0]);
        ctx.lineTo(...q[3]);
        ctx.stroke();
      }
    }

    const anchor = surface(2.6, 0.77);
    const ui = surface(4.67, -0.28),
      uj = surface(5.32, 0);
    const explored = { x: anchor.x + gamma * (uj.x - ui.x), y: anchor.y + gamma * (uj.y - ui.y) };
    const start = project(anchor),
      end = project(explored);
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
    arrow(project(ui), project(uj), false);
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
    marker(project(ui), "uᵢ", "right");
    marker(project(uj), "uⱼ", "left");
    marker(start, "uₐ", "right");
    marker(end, "û", "left", true);
  }
  let frame = 0;
  function schedule() {
    if (!frame)
      frame = requestAnimationFrame(() => {
        frame = 0;
        draw();
      });
  }
  if (ctx) {
    slider.addEventListener("input", schedule);
    new ResizeObserver(schedule).observe(canvas.parentElement);
    document.fonts.ready.then(schedule);
    schedule();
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
