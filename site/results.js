(() => {
  const section = document.querySelector(".ed-results");
  if (!section) return;

  // Table 1, in paper order: ProDesign, PersonaQA, AdCreate.
  // Each triplet contains MPCS, Dist10, and Util10.
  const scores = {
    llama: [
      ["direct",    0.832, 1.74, 1.59, 0.819, 2.11, 1.56, 0.792, 2.69, 1.55],
      ["minp",      0.799, 2.49, 1.63, 0.771, 2.59, 1.41, 0.738, 3.31, 1.64],
      ["pless",     0.891, 1.14, 1.36, 0.873, 1.40, 1.43, 0.886, 1.44, 1.34],
      ["cfd",       0.827, 1.88, 1.57, 0.790, 2.80, 1.80, 0.779, 2.73, 1.50],
      ["moc",       0.816, 2.17, 1.63, 0.779, 2.99, 1.71, 0.714, 3.69, 1.57],
      ["enhance",   0.814, 2.34, 1.66, 0.772, 3.15, 1.72, 0.710, 3.88, 1.55],
      ["decode",    0.815, 2.27, 1.68, 0.776, 3.14, 1.83, 0.681, 3.93, 1.77],
    ],
    qwen: [
      ["direct",    0.841, 1.59, 1.63, 0.845, 1.83, 1.70, 0.861, 1.67, 1.51],
      ["minp",      0.799, 2.56, 1.80, 0.809, 2.37, 1.76, 0.831, 2.14, 1.60],
      ["pless",     0.899, 1.10, 1.42, 0.897, 1.16, 1.45, 0.921, 1.11, 1.30],
      ["cfd",       0.805, 2.36, 1.71, 0.801, 2.56, 1.87, 0.840, 1.89, 1.52],
      ["moc",       0.724, 4.94, 1.81, 0.781, 3.08, 1.84, 0.755, 3.23, 1.55],
      ["enhance",   0.715, 5.13, 1.83, 0.768, 3.41, 1.94, 0.743, 3.46, 1.50],
      ["decode",    0.755, 4.76, 2.01, 0.763, 3.41, 2.01, 0.706, 4.28, 1.72],
    ],
    gpt: [
      ["direct",    0.910, 1.04, 1.41, 0.930, 1.01, 1.20, 0.892, 1.16, 1.49],
      ["cfd",       0.895, 1.23, 1.46, 0.909, 1.12, 1.33, 0.802, 2.61, 1.91],
      ["moc",       0.873, 1.26, 1.56, 0.897, 1.26, 1.33, 0.813, 2.59, 1.86],
      ["enhance",   0.873, 1.37, 1.57, 0.887, 1.43, 1.41, 0.798, 2.96, 1.92],
    ],
    gemini: [
      ["direct",    0.796, 2.81, 1.88, 0.902, 1.07, 1.45, 0.812, 2.43, 1.81],
      ["cfd",       0.741, 3.89, 2.04, 0.794, 2.64, 1.88, 0.687, 5.07, 2.41],
      ["moc",       0.687, 6.90, 2.25, 0.757, 3.50, 2.12, 0.657, 6.57, 2.56],
      ["enhance",   0.681, 6.87, 2.36, 0.748, 3.77, 2.21, 0.641, 7.12, 2.61],
    ],
  };
  const methods = {
    direct: "Direct sampling", minp: "min-p sampling (τ = 2)", pless: "p-less sampling (τ = 2)",
    cfd: "CFD", moc: "MoC", enhance: "ExpEnhance", decode: "ExpDecode",
  };
  const metricStart = {design: 1, persona: 4, poster: 7};
  const controls = section.querySelector(".ed-results-controls");
  const backbone = section.querySelector("#ed-backbone");
  const table = section.querySelector("table");

  function renderTable() {
    const activeBenchmark = controls.querySelector('input[name="ed-benchmark"]:checked');
    const start = metricStart[activeBenchmark.value];
    const rows = scores[backbone.value];
    const best = [
      Math.min(...rows.map(row => row[start])),
      Math.max(...rows.map(row => row[start + 1])),
      Math.max(...rows.map(row => row[start + 2])),
    ];
    const body = document.createElement("tbody");
    for (const row of rows) {
      const tr = body.insertRow();
      const method = row[0];
      if (method === "enhance" || method === "decode") tr.className = "ed-proposed";
      const label = document.createElement("th");
      label.scope = "row";
      label.textContent = methods[method];
      tr.append(label);
      best.forEach((target, index) => {
        const value = row[start + index];
        const cell = tr.insertCell();
        const text = value.toFixed(index === 0 ? 3 : 2);
        if (value === target) {
          const strong = document.createElement("strong");
          strong.textContent = text;
          cell.append(strong);
        } else {
          cell.textContent = text;
        }
      });
    }
    table.tBodies[0].replaceWith(body);
    const benchmarkName = activeBenchmark.labels[0].textContent.trim();
    table.caption.textContent = `Table 1. ${benchmarkName} with ${backbone.selectedOptions[0].textContent}`;
  }
  controls.hidden = false;
  controls.addEventListener("change", renderTable);
  renderTable();
})();
