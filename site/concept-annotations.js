/* Positions use the same projection as the wireframe, in CSS pixels. */
window.createConceptAnnotations = function (field) {
  const concepts = [
    { t: 0.25, v: -0.57, name: "Architect", icon: "📐" },
    { t: 0.83, v: 0.66, name: "Researcher", icon: "🔬" },
    { t: 1.56, v: 0.92, name: "Gardener", icon: "🌱" },
    { t: 2.8, v: -0.65, name: "Designer", icon: "✏️" },
    { t: 3.37, v: 0.56, name: "Musician", icon: "🎵" },
    { t: 3.86, v: -0.68, name: "Chef", icon: "🍳" },
    { t: 4.64, v: 0.55, name: "Librarian", icon: "📚" },
    { t: 5.35, v: -0.48, name: "Coach", icon: "🏅" },
    { t: 5.61, v: 0.78, name: "Pilot", icon: "✈️" },
    { t: 6.04, v: 0.12, name: "Astronomer", icon: "🔭" },
  ];
  function element(tag, className, parent) {
    const node = document.createElement(tag);
    node.className = className;
    parent.append(node);
    return node;
  }
  const overlay = element("div", "concept-overlay", field);
  const pins = concepts.map(({ name }, index) => {
    const pin = element("button", "concept-pin", overlay);
    pin.type = "button";
    pin.dataset.index = index;
    pin.setAttribute("aria-label", name);
    pin.setAttribute("aria-expanded", "false");
    pin.setAttribute("aria-controls", "concept-detail");
    return pin;
  });
  function makeLabel(kind, symbol, name, emoji) {
    const lead = element("span", "concept-lead " + kind, overlay);
    const chip = element("span", "concept-chip " + kind, overlay);
    if (symbol) element("span", "concept-symbol", chip).textContent = symbol;
    const icon = element("span", "concept-emoji", chip);
    icon.setAttribute("aria-hidden", "true");
    icon.textContent = emoji;
    const text = element("span", "concept-name", chip);
    text.textContent = name;
    return { chip, icon, text, lead };
  }
  const labels = {
    source: makeLabel("source", "uᵢ", "Employee", "💼"),
    destination: makeLabel("source", "uⱼ", "Employer", "🏢"),
    anchor: makeLabel("anchor", "uₐ", "Student", "🎓"),
    target: makeLabel("target", "û", "", ""),
  };
  const detail = makeLabel("detail", "", "", "");
  detail.chip.id = "concept-detail";
  detail.chip.hidden = detail.lead.hidden = true;
  const pause = field.querySelector(".surface-motion");
  let width, height, pauseRect;
  let current = -1, pinned = -1, lastMain, lastPoints;
  let manual = -1, tourIndex = -1, sceneTime = 0, nextTourAt = 0;
  const secondsPerConcept = 1;

  function measure(label) {
    label.width = label.chip.offsetWidth;
    label.height = label.chip.offsetHeight;
  }
  function resize() {
    const bounds = field.getBoundingClientRect();
    width = bounds.width;
    height = bounds.height;
    const button = pause.getBoundingClientRect();
    pauseRect = { x: button.left - bounds.left, y: button.top - bounds.top, w: button.width, h: button.height };
    Object.values(labels).forEach(measure);
    if (current >= 0) measure(detail);
  }
  function setRole({ name, icon }) {
    labels.target.text.textContent = name;
    labels.target.icon.textContent = icon;
    measure(labels.target);
  }
  function showDetail(index) {
    if (current === index) return;
    if (current >= 0) pins[current].setAttribute("aria-expanded", "false");
    current = index;
    detail.chip.hidden = detail.lead.hidden = index < 0;
    if (index >= 0) {
      detail.icon.textContent = concepts[index].icon;
      detail.text.textContent = concepts[index].name;
      pins[index].setAttribute("aria-expanded", "true");
      measure(detail);
    }
  }
  function select(index) {
    manual = index;
    nextTourAt = sceneTime + secondsPerConcept;
    if (current === index) return;
    showDetail(index);
    if (lastMain) draw(lastMain, lastPoints);
  }
  // An idle pointer can keep reading a label while its surface point moves.
  field.addEventListener("pointermove", (event) => {
    if (pinned >= 0 || event.pointerType === "touch") return;
    if (detail.chip.contains(event.target)) {
      select(current);
      return;
    }
    const pin = event.target.closest(".concept-pin") || overlay.querySelector(".concept-pin:focus-visible");
    if (pin) select(Number(pin.dataset.index));
    else if (manual >= 0) select(-1);
  });
  field.addEventListener("pointerleave", () => {
    if (manual >= 0 && pinned < 0 && !pins.includes(document.activeElement)) select(-1);
  });
  overlay.addEventListener("focusin", (event) => {
    if (!event.target.matches(".concept-pin")) return;
    pinned = -1;
    select(Number(event.target.dataset.index));
  });
  overlay.addEventListener("focusout", () => { pinned = -1; select(-1); });
  overlay.addEventListener("click", (event) => {
    const pin = event.target.closest(".concept-pin");
    if (!pin) return;
    const index = Number(pin.dataset.index);
    pinned = pinned === index ? -1 : index;
    select(pinned);
  });
  function dismiss() { pinned = -1; select(-1); }
  document.addEventListener("pointerdown", (event) => {
    if (manual >= 0 && !event.target.closest(".concept-pin, #concept-detail")) dismiss();
  });
  document.addEventListener("keydown", (event) => {
    if (current >= 0 && event.key === "Escape") dismiss();
  });

  const clamp = (n, min, max) => Math.max(min, Math.min(max, n));
  function overlap(a, b, gap = 4) {
    return Math.max(0, Math.min(a.x + a.w, b.x + b.w + gap) - Math.max(a.x, b.x - gap)) *
      Math.max(0, Math.min(a.y + a.h, b.y + b.h + gap) - Math.max(a.y, b.y - gap));
  }
  function translate(x, y) { return `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px)`; }

  // Favor the outside of each arrow. Switch sides only when a label, node,
  // or control would be covered, so the callouts stay legible in motion.
  function place(label, point, side, occupied) {
    const { sx, sy } = point;
    const w = label.width, h = label.height;
    const directions = [[side, 0], [side, -1], [side, 1], [0, -1], [0, 1], [-side, 0], [-side, -1], [-side, 1]];
    let best, bestIndex, bestScore = Infinity;
    // At narrow folds a second row can be clearer than overlapping two chips.
    for (const reach of [0, h + 6, 2 * (h + 6), 3 * (h + 6)]) {
      directions.forEach(([dx, dy], i) => {
        const left = sx + dx * (w / 2 + 11 + reach) - w / 2;
        const top = sy + dy * (h / 2 + 9 + reach) - h / 2;
        const x = clamp(left, 5, width - w - 5), y = clamp(top, 5, height - h - 5);
        const rect = { x, y, w, h };
        const area = occupied.reduce((sum, box) => sum + overlap(rect, box), 0);
        const index = reach + i;
        const score = (area ? 1000 + area : 0) + Math.abs(x - left) + Math.abs(y - top) +
          reach + i * 3 + (index === label.placement ? -2 : 0);
        if (score < bestScore) { bestScore = score; best = rect; bestIndex = index; }
      });
      if (bestScore < 1000) break;
    }
    label.placement = bestIndex;
    const { x, y } = best;
    label.chip.style.transform = translate(x, y);
    const ex = clamp(sx, x + 3, x + w - 3), ey = clamp(sy, y + 3, y + h - 3);
    const angle = Math.atan2(ey - sy, ex - sx);
    const length = Math.max(0, Math.hypot(ex - sx, ey - sy) - 5);
    label.lead.style.transform = translate(sx + 5 * Math.cos(angle), sy + 5 * Math.sin(angle)) +
      ` rotate(${angle}rad) scaleX(${length})`;
    return best;
  }
  function draw(main, points, seconds = sceneTime, playing = false) {
    lastMain = main;
    lastPoints = points;
    sceneTime = seconds;
    // Use the projection clock so pausing or scrolling away freezes the tour too.
    if (playing && manual < 0 && sceneTime >= nextTourAt) {
      tourIndex = (tourIndex + 1) % concepts.length;
      showDetail(tourIndex);
      nextTourAt = sceneTime + secondsPerConcept;
    }
    const boxes = Object.values(main).map(({ sx, sy }) => ({ x: sx - 5, y: sy - 5, w: 10, h: 10 }));
    const occupied = [pauseRect, ...boxes];
    if (current >= 0) {
      const { sx, sy } = points[current];
      occupied.push({ x: sx - 5, y: sy - 5, w: 10, h: 10 });
    }
    for (const [key, opposite] of [["source", "destination"], ["destination", "source"], ["anchor", "target"], ["target", "anchor"]]) {
      const dx = main[key].sx - main[opposite].sx, dy = main[key].sy - main[opposite].sy;
      const side = Math.sign(Math.abs(dx) < 0.35 * Math.abs(dy) ? dy : dx) || 1;
      occupied.push(place(labels[key], main[key], side, occupied));
    }
    if (current >= 0) occupied.push(place(detail, points[current], 1, occupied));
    const shown = current < 0 ? [] : [points[current]];
    const byDepth = points.map((_, i) => i).sort((a, b) => points[b].depth - points[a].depth);
    for (const i of byDepth) {
      const { sx, sy, depth } = points[i];
      const pin = pins[i];
      pin.style.transform = translate(sx, sy);
      pin.classList.toggle("far", depth < -0.2);
      const core = { x: sx - 4, y: sy - 4, w: 8, h: 8 };
      const obscured = i !== current && (occupied.some((box) => overlap(core, box, 1) > 0) ||
        shown.some((other) => Math.hypot(sx - other.sx, sy - other.sy) < 18));
      pin.style.visibility = obscured ? "hidden" : "";
      if (!obscured && i !== current) shown.push(points[i]);
    }
  }
  return { concepts, resize, setRole, draw };
};
