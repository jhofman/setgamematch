/* Set Finder: the page logic. The vision lives in setvision.js. */
(function () {
  "use strict";

  const SV = window.SetVision;
  const $ = (id) => document.getElementById(id);
  const INK = window.SetCards.INK;
  // outline colours for the sets (chosen to stay distinct on a photo)
  const HIGHLIGHT = "#2f81f7";   // outline of the highlighted set on the photo

  const SHOW_MAX = 1600;   // longest side of the photo as displayed
  const FULL_MAX = 4096;   // longest side handed to the detector (canvas size limits on phones)

  // revealed: whether the sets are shown, or only how many there are
  const state = { cards: [], sets: [], selected: null, revealed: false, image: null, drawing: true };

  // card drawings live in cards.js, shared with the "How it works" page
  const { symbolMarkup, cardSVG } = window.SetCards;

  // ------------------------------------------------------------ photo canvas
  const photo = $("photo");
  const ctx = photo.getContext("2d", { willReadFrequently: true });

  function tracePath(quad, shrinkBy) {
    const cx = quad.reduce((s, p) => s + p[0], 0) / 4, cy = quad.reduce((s, p) => s + p[1], 0) / 4;
    ctx.beginPath();
    quad.forEach((p, i) => {
      const x = cx + (p[0] - cx) * (1 - shrinkBy), y = cy + (p[1] - cy) * (1 - shrinkBy);
      if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
    });
    ctx.closePath();
  }

  function draw() {
    if (!state.image) return;
    const unit = Math.max(photo.width, photo.height) / 1000;
    ctx.putImageData(state.image, 0, 0);
    ctx.lineJoin = "round";
    // what was read, drawn over each card: a misread is a drawing that doesn't match
    if (state.drawing) for (const card of state.cards) drawReading(card, { outline: 1, pattern: 1, colour: 1, alpha: READING_ALPHA });

    if (state.revealed && state.selected !== null && state.sets[state.selected]) {
      // spotlight one set: dim everything except its three cards
      const triple = state.sets[state.selected];
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, photo.width, photo.height);
      for (const i of triple) {
        const q = state.cards[i].quad;
        ctx.moveTo(q[0][0], q[0][1]);
        for (let k = 3; k >= 1; k--) ctx.lineTo(q[k][0], q[k][1]);   // opposite winding punches a hole
        ctx.closePath();
      }
      ctx.fillStyle = "rgba(0, 0, 0, 0.62)";
      ctx.fill("evenodd");
      ctx.restore();
      ctx.strokeStyle = HIGHLIGHT;
      ctx.lineWidth = 6 * unit;
      for (const i of triple) { tracePath(state.cards[i].quad, 0); ctx.stroke(); }
      return;
    }

    // nothing highlighted: a thin outline round every card that was found
    ctx.strokeStyle = "rgba(255, 255, 255, 0.9)";
    ctx.lineWidth = 3 * unit;
    for (const card of state.cards) { tracePath(card.quad, 0); ctx.stroke(); }
  }

  // ---------------------------------------------------------------- results
  function plural(n, word) { return `${n} ${word}${n === 1 ? "" : "s"}`; }

  function render() {
    state.sets = SV.findSets(state.cards);
    if (state.selected !== null && state.selected >= state.sets.length) state.selected = state.sets.length ? 0 : null;
    const summary = $("summary"), sets = $("sets");

    if (!state.cards.length) {
      summary.innerHTML = "No cards found<small>Try again with the cards on a darker, plain surface, " +
        "all fully in the frame and not touching.</small>";
    } else if (!state.sets.length) {
      summary.innerHTML = `No sets among ${plural(state.cards.length, "card")}<small>` +
        "If every drawing matches its card, deal three more. Tap a card to fix it.</small>";
    } else {
      summary.innerHTML = `${plural(state.sets.length, "set")} among ${plural(state.cards.length, "card")}` +
        "<small>What was read is drawn on each card. Tap a card to fix it.</small>";
    }
    const tip = $("sets-box").querySelector("small");
    tip.textContent = !state.revealed ? (state.sets.length > 1 ? "Can you find them?" : "Can you find it?")
      : state.sets.length > 1 ? "Tap one to show it on the photo" : "Shown on the photo";
    $("hide-sets").hidden = !state.revealed;
    $("sets-box").hidden = !state.sets.length;
    $("set-count").textContent = state.sets.length;
    $("show-drawing").hidden = !state.cards.length || !!anim;
    showDrawingLabel();

    sets.innerHTML = "";
    if (!state.revealed && state.sets.length) {
      const b = document.createElement("button");
      b.className = "reveal";
      b.textContent = state.sets.length > 1 ? `Show the ${state.sets.length} sets` : "Show the set";
      b.addEventListener("click", () => {
        state.revealed = true;
        state.selected = 0;
        render();
        $("stage").scrollIntoView({ behavior: "smooth", block: "nearest" });
      });
      sets.appendChild(b);
    }
    if (state.revealed) state.sets.forEach((triple, n) => {
      const b = document.createElement("button");
      b.className = "set";
      b.setAttribute("aria-pressed", String(state.selected === n));
      b.setAttribute("aria-label", "Set " + (n + 1) + ": " + triple.map((i) => SV.cardName(state.cards[i])).join(", "));
      b.innerHTML = triple.map((i) => cardSVG(state.cards[i])).join("");
      b.addEventListener("click", () => {
        state.selected = state.selected === n ? null : n;
        render();
        if (state.selected !== null) $("stage").scrollIntoView({ behavior: "smooth", block: "nearest" });
      });
      sets.appendChild(b);
    });

    draw();
  }

  function showDrawingLabel() {
    const b = $("show-drawing");
    b.setAttribute("aria-pressed", String(state.drawing));
    b.querySelector("span").textContent = state.drawing ? "Hide drawing" : "Show drawing";
  }
  $("show-drawing").addEventListener("click", (e) => {
    e.stopPropagation();
    state.drawing = !state.drawing;
    showDrawingLabel();
    draw();
  });

  // ----------------------------------------------------------------- editor
  const editor = $("editor");
  let editing = -1;
  const FIELDS = [
    ["number", SV.NUMBERS], ["color", SV.COLORS], ["shading", SV.SHADINGS], ["shape", SV.SHAPES],
  ];

  function openEditor(i) {
    editing = i;
    const card = state.cards[i];
    $("editor-preview").innerHTML = cardSVG(card);
    $("editor-fields").innerHTML = FIELDS.map(([key, options]) =>
      `<fieldset class="field"><legend>${key}</legend>` + options.map((o) =>
        `<label><input type="radio" name="${key}" value="${o}"${card[key] === o ? " checked" : ""}>${o}</label>`
      ).join("") + "</fieldset>").join("");
    editor.showModal();
  }

  $("editor-fields").addEventListener("change", (e) => {
    const card = state.cards[editing];
    if (!card) return;
    card[e.target.name] = e.target.name === "number" ? Number(e.target.value) : e.target.value;
    $("editor-preview").innerHTML = cardSVG(card);
  });
  $("editor-remove").addEventListener("click", () => {
    state.cards.splice(editing, 1);
    editor.close();
  });
  editor.addEventListener("close", () => { state.selected = 0; render(); });

  $("hide-sets").addEventListener("click", () => { state.revealed = false; render(); });

  // tapping a card on the photo opens it too
  photo.addEventListener("click", (e) => {
    if (anim) { if (anim.stepping) anim.next(); else stopAnimation(); return; }
    const r = photo.getBoundingClientRect();
    // the canvas is letterboxed by object-fit: contain
    const scale = Math.min(r.width / photo.width, r.height / photo.height);
    const x = (e.clientX - r.left - (r.width - photo.width * scale) / 2) / scale;
    const y = (e.clientY - r.top - (r.height - photo.height * scale) / 2) / scale;
    const hit = state.cards.findIndex((c) => inside([x, y], c.quad));
    if (hit >= 0) openEditor(hit);
    else if (state.selected !== null) { state.selected = null; render(); }
  });

  function inside(p, quad) {
    let sign = 0;
    for (let k = 0; k < 4; k++) {
      const a = quad[k], b = quad[(k + 1) % 4];
      const cr = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
      if (cr !== 0) {
        if (sign === 0) sign = cr > 0 ? 1 : -1;
        else if ((cr > 0) !== (sign > 0)) return false;
      }
    }
    return true;
  }

  // ------------------------------------------------------ detection animation
  // A short replay of what the detector did, drawn on the photo itself:
  // weakest colour channel -> threshold -> card outlines -> each attribute,
  // with a panel under the photo showing the rule used at each step.
  let anim = null;
  const RULES = SV.RULES || null;

  function weakestAndThreshold(image) {
    const { data, width, height } = image;
    const grey = new ImageData(width, height), bw = new ImageData(width, height);
    const hist = new Float64Array(256);
    const n = width * height;
    for (let i = 0; i < n; i++) {
      const v = Math.min(data[i * 4], data[i * 4 + 1], data[i * 4 + 2]);
      hist[v]++;
      grey.data[i * 4] = grey.data[i * 4 + 1] = grey.data[i * 4 + 2] = v;
      grey.data[i * 4 + 3] = 255;
    }
    // Otsu's threshold, as the detector uses
    let sumAll = 0;
    for (let t = 0; t < 256; t++) sumAll += t * hist[t];
    let best = 0, bestVar = -1, w0 = 0, sum0 = 0;
    for (let t = 0; t < 256; t++) {
      w0 += hist[t];
      if (!w0) continue;
      const w1 = n - w0;
      if (!w1) break;
      sum0 += t * hist[t];
      const d = sum0 / w0 - (sumAll - sum0) / w1, v = w0 * w1 * d * d;
      if (v > bestVar) { bestVar = v; best = t; }
    }
    for (let i = 0; i < n; i++) {
      const v = grey.data[i * 4] > best ? 255 : 0;
      bw.data[i * 4] = bw.data[i * 4 + 1] = bw.data[i * 4 + 2] = v;
      bw.data[i * 4 + 3] = 255;
    }
    const toCanvas = (img) => {
      const c = document.createElement("canvas");
      c.width = width; c.height = height;
      c.getContext("2d").putImageData(img, 0, 0);
      return c;
    };
    return { photo: toCanvas(image), grey: toCanvas(grey), bw: toCanvas(bw), hist, threshold: best };
  }

  const ease = (x) => (x <= 0 ? 0 : x >= 1 ? 1 : x * x * (3 - 2 * x));
  const clamp01 = (x) => Math.min(1, Math.max(0, x));

  /** Where photo pixel (x, y) lands in the stage, in CSS pixels (the canvas is letterboxed). */
  function photoToStage() {
    const r = photo.getBoundingClientRect(), st = $("stage").getBoundingClientRect();
    const k = Math.min(r.width / photo.width, r.height / photo.height);
    const ox = r.left - st.left + (r.width - photo.width * k) / 2, oy = r.top - st.top + (r.height - photo.height * k) / 2;
    return (p) => [ox + p[0] * k, oy + p[1] * k];
  }

  function showCaption(n, text) {
    const c = $("caption");
    c.hidden = !text;
    if (text) c.innerHTML = `<span class="n">${n}</span>${text}`;
  }

  // ---- the reading, drawn back over the photo
  // Each symbol is drawn where the detector found it, through the card's
  // perspective, so a wrong number, shape, shading or colour stands out.
  const READING_ALPHA = 0.6;

  const SQUIGGLE_UNIT = (function () {   // the squiggle, scaled to a unit box
    const pts = window.SetCards.SQUIGGLE_POINTS;
    const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    return pts.map((p) => [(p[0] - x0) / (x1 - x0), (p[1] - y0) / (y1 - y0)]);
  })();

  /** A symbol's outline in a unit box; `aspect` is its height over width on the card. */
  function unitOutline(shape, aspect) {
    if (shape === "diamond") return [[0.5, 0], [1, 0.5], [0.5, 1], [0, 0.5]];
    if (shape === "squiggle") return SQUIGGLE_UNIT;
    // an oval: two half circles of the symbol's width, joined by straight sides
    const ry = Math.min(0.5, 0.5 / aspect), pts = [];
    for (let k = 0; k <= 16; k++) {
      const a = Math.PI * (1 + k / 16);
      pts.push([0.5 + 0.5 * Math.cos(a), ry + ry * Math.sin(a)]);
    }
    for (let k = 0; k <= 16; k++) {
      const a = Math.PI * k / 16;
      pts.push([0.5 + 0.5 * Math.cos(a), 1 - ry + ry * Math.sin(a)]);
    }
    return pts;
  }

  /** Where the symbols are on the flattened card: as found, or (after a correction) in their slots. */
  function symbolBoxes(card) {
    const found = (card.symbols || []).slice().sort((a, b) => a.x - b.x);
    if (found.length === card.number) return found;
    const W = SV.CARD_W || 300, H = SV.CARD_H || 200, pitch = RULES ? RULES.pitch : 0.283;
    const avg = (key, dflt) => (found.length ? found.reduce((s, b) => s + b[key], 0) / found.length : dflt);
    const w = avg("w", 0.18 * W), h = avg("h", 0.66 * H);
    return Array.from({ length: card.number }, (_, i) => ({
      x: W * (0.5 + (i - (card.number - 1) / 2) * pitch) - w / 2, y: H / 2 - h / 2, w, h,
    }));
  }

  const dist = (a, b) => Math.hypot(b[0] - a[0], b[1] - a[1]);
  const geometry = new WeakMap();

  /** Each symbol of the card's reading in photo pixels: outline, stripes and line width. */
  function readingGeometry(card) {
    const key = card.number + card.shape + card.quad.join();
    const cached = geometry.get(card);
    if (cached && cached.key === key) return cached.symbols;
    const map = (u, v) => SV.cardToPhoto(card.quad, u, v);
    const symbols = symbolBoxes(card).map((b) => {
      const poly = unitOutline(card.shape, b.h / b.w).map((p) => map(b.x + p[0] * b.w, b.y + p[1] * b.h));
      const along = [0];          // distance round the outline, for drawing it bit by bit
      for (let k = 1; k <= poly.length; k++) along.push(along[k - 1] + dist(poly[k - 1], poly[k % poly.length]));
      const n = Math.max(6, Math.round(b.h / 8)), stripes = [];
      for (let k = 1; k < n; k++) {
        const v = b.y + b.h * k / n;
        stripes.push([map(b.x - 2, v), map(b.x + b.w + 2, v)]);
      }
      const width = dist(map(b.x, b.y + b.h / 2), map(b.x + b.w, b.y + b.h / 2));
      return { poly, along, stripes, line: Math.max(1.2, 0.06 * width) };
    });
    geometry.set(card, { key, symbols });
    return symbols;
  }

  function mix(a, b, f) {
    const pa = [1, 3, 5].map((i) => parseInt(a.slice(i, i + 2), 16)), pb = [1, 3, 5].map((i) => parseInt(b.slice(i, i + 2), 16));
    return `rgb(${pa.map((v, i) => Math.round(v + (pb[i] - v) * f)).join(",")})`;
  }

  /**
   * Draw a card's reading. Each part runs 0..1: `outline` traces the shapes,
   * `pattern` fills in the shading, `colour` turns white into the ink.
   */
  function drawReading(card, o) {
    if (!SV.cardToPhoto || !o.alpha) return;     // an older detector script still cached
    const colour = mix("#ffffff", INK[card.color], o.colour);
    ctx.save();
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    for (const s of readingGeometry(card)) {
      const outline = () => {
        ctx.beginPath();
        s.poly.forEach((p, k) => (k ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
        ctx.closePath();
      };
      // wash out the ink inside, so that what shows is the reading's shading:
      // a solid symbol read as open comes out pale (white drawn on white would
      // vanish, so this waits for the colour)
      if (o.pattern > 0 && o.colour > 0) {
        outline();
        ctx.globalAlpha = 0.6 * o.colour;
        ctx.fillStyle = "#eeebe4";
        ctx.fill();
      }
      if (o.pattern > 0 && card.shading === "solid") {
        outline();
        ctx.globalAlpha = Math.min(1, 1.3 * o.alpha) * o.pattern;
        ctx.fillStyle = colour;
        ctx.fill();
      } else if (o.pattern > 0 && card.shading === "striped") {
        ctx.save();
        outline();
        ctx.clip();
        ctx.globalAlpha = o.alpha;
        ctx.strokeStyle = colour;
        ctx.lineWidth = 0.5 * s.line;
        ctx.beginPath();
        for (const [a, b] of s.stripes.slice(0, Math.ceil(s.stripes.length * o.pattern))) {
          ctx.moveTo(a[0], a[1]);
          ctx.lineTo(b[0], b[1]);
        }
        ctx.stroke();
        ctx.restore();
      }
      if (o.outline > 0) {
        // the outline, traced a fraction of the way round
        let left = o.outline * s.along[s.along.length - 1];
        ctx.beginPath();
        ctx.moveTo(s.poly[0][0], s.poly[0][1]);
        for (let k = 1; k <= s.poly.length && left > 0; k++) {
          const a = s.poly[k - 1], b = s.poly[k % s.poly.length], seg = s.along[k] - s.along[k - 1];
          const f = seg ? Math.min(1, left / seg) : 1;
          ctx.lineTo(a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f);
          left -= seg;
        }
        ctx.globalAlpha = o.alpha;
        ctx.strokeStyle = colour;
        ctx.lineWidth = s.line;
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  /** Card i's outline, traced a fraction f of the way round, with its corners once complete. */
  function traceOutline(quad, f, unit) {
    const sides = [0, 1, 2, 3].map((k) => Math.hypot(quad[(k + 1) % 4][0] - quad[k][0], quad[(k + 1) % 4][1] - quad[k][1]));
    let left = f * sides.reduce((a, b) => a + b, 0);
    ctx.beginPath();
    ctx.moveTo(quad[0][0], quad[0][1]);
    for (let k = 0; k < 4 && left > 0; k++) {
      const a = quad[k], b = quad[(k + 1) % 4], t = Math.min(1, left / sides[k]);
      ctx.lineTo(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t);
      left -= sides[k];
    }
    ctx.strokeStyle = HIGHLIGHT;
    ctx.lineWidth = 4 * unit;
    ctx.stroke();
    if (f >= 1) {
      for (const p of quad) {
        ctx.beginPath();
        ctx.arc(p[0], p[1], 6 * unit, 0, 2 * Math.PI);
        ctx.fillStyle = "#fff";
        ctx.fill();
        ctx.lineWidth = 2.5 * unit;
        ctx.stroke();
      }
    }
  }

  /** A box (in flattened-card coordinates) mapped back into the photo. */
  function cardBox(card, x, y, w, h) {
    return [SV.cardToPhoto(card.quad, x, y), SV.cardToPhoto(card.quad, x + w, y),
      SV.cardToPhoto(card.quad, x + w, y + h), SV.cardToPhoto(card.quad, x, y + h)];
  }

  /** Each symbol's box, and the inner region whose ink decides the shading. */
  function symbolOutlines(card) {
    if (!SV.cardToPhoto) return [];     // an older detector script still cached: skip the boxes
    return (card.symbols || []).map((sy) => {
      const r = Math.max(2, Math.round(0.25 * sy.w));     // the same shrink the detector uses
      return {
        box: cardBox(card, sy.x, sy.y, sy.w, sy.h),
        core: cardBox(card, sy.x + r, sy.y + r, Math.max(1, sy.w - 2 * r), Math.max(1, sy.h - 2 * r)),
      };
    });
  }

  function strokePoly(poly, grow) {
    const cx = poly.reduce((s, p) => s + p[0], 0) / 4, cy = poly.reduce((s, p) => s + p[1], 0) / 4;
    ctx.beginPath();
    poly.forEach((p, k) => {
      const x = cx + (p[0] - cx) * grow, y = cy + (p[1] - cy) * grow;
      if (k) ctx.lineTo(x, y); else ctx.moveTo(x, y);
    });
    ctx.closePath();
  }

  // ---- badges: one per card, gaining a piece at each attribute step
  const ATTRS = ["number", "shape", "shading", "color"];   // the order of the steps

  const NEUTRAL = "#57606a";

  function badgePiece(card, step) {
    const ink = INK[card.color];
    if (step === "number") return `<b>${card.number}</b>`;
    if (step === "color") return `<i class="swatch-dot" style="background:${ink}"></i>`;
    // the colour comes last, so the shape and shading pieces are drawn in grey
    if (step === "shading") {
      const fill = card.shading === "solid" ? NEUTRAL : card.shading === "striped" ? "url(#stripe-grey)" : "#fff";
      return `<svg viewBox="0 0 22 22"><rect x="2" y="2" width="18" height="18" rx="4" fill="${fill}" stroke="${NEUTRAL}" stroke-width="2.5"/></svg>`;
    }
    const shape = symbolMarkup({ color: card.color, shading: "open", shape: card.shape }).replace(ink, NEUTRAL);
    return `<svg viewBox="-2 -2 44 84" class="tall">${shape}</svg>`;
  }

  function makeBadge(card) {
    const map = photoToStage();
    const q = card.quad.map(map);
    // sit just above the middle of the card's top edge, so the symbols stay in view
    let top = 0;
    for (let k = 1; k < 4; k++) {
      if (q[k][1] + q[(k + 1) % 4][1] < q[top][1] + q[(top + 1) % 4][1]) top = k;
    }
    const d = document.createElement("div");
    d.className = "badge";
    d.style.left = (q[top][0] + q[(top + 1) % 4][0]) / 2 + "px";
    d.style.top = (q[top][1] + q[(top + 1) % 4][1]) / 2 + "px";
    $("overlay").appendChild(d);
    return d;
  }

  function addBadgePiece(badge, card, step, instant) {
    const span = document.createElement("span");
    span.className = instant ? "piece instant" : "piece";
    span.innerHTML = badgePiece(card, step);
    badge.appendChild(span);
  }

  // ---- the rule panel under the photo
  const svgNS = "http://www.w3.org/2000/svg";
  function svgEl(name, attrs, parent) {
    const e = document.createElementNS(svgNS, name);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function svgText(parent, x, y, str, attrs) {
    const t = svgEl("text", Object.assign({ x, y, class: "rule-label" }, attrs || {}), parent);
    t.textContent = str;
    return t;
  }
  /** A marker that pops in after `delay` ms: one per card. */
  function marker(parent, x, y, color, delay) {
    const c = svgEl("circle", { cx: x, cy: y, r: 4.5, fill: color, class: "rule-dot" }, parent);
    c.style.animationDelay = delay + "ms";
    c.style.transformOrigin = `${x}px ${y}px`;
    return c;
  }

  function drawRule(step, ctxInfo) {
    const panel = $("rule"), chart = $("rule-chart");
    $("rule-caption").innerHTML = step.text ? `<span class="n">${step.n}</span>${step.text}` : "";
    chart.innerHTML = "";
    const W = Math.max(260, chart.clientWidth || panel.clientWidth - 24), H = 58;
    chart.setAttribute("viewBox", `0 0 ${W} ${H}`);
    chart.setAttribute("height", H);
    const { cards, stagger, hist, threshold } = ctxInfo;
    const L = 8, R = W - 8;
    const show = (on) => { chart.style.display = on ? "" : "none"; };

    if (step.key === "bw" && hist) {
      // brightness histogram of the weakest channel, and the cut-off
      show(true);
      let max = 0;
      for (let v = 0; v < 256; v++) max = Math.max(max, hist[v]);
      const sx = (v) => L + v / 255 * (R - L), base = 40;
      let d = `M${sx(0)},${base}`;
      for (let v = 0; v < 256; v++) d += `L${sx(v).toFixed(1)},${(base - Math.sqrt(hist[v] / max) * 34).toFixed(1)}`;
      d += `L${sx(255)},${base}Z`;
      svgEl("path", { d, class: "rule-hist" }, chart);
      svgEl("line", { x1: sx(threshold), x2: sx(threshold), y1: 2, y2: base, class: "rule-cut" }, chart);
      svgText(chart, sx(threshold) - 6, 54, "table", { "text-anchor": "end" });
      svgText(chart, sx(threshold) + 6, 54, "cards", {});
      svgText(chart, L, 54, "dark", {});
      svgText(chart, R, 54, "bright", { "text-anchor": "end" });
      return;
    }
    if (!RULES || !ATTRS.includes(step.key)) { show(false); return; }
    show(true);

    if (step.key === "number") {
      // the three slot layouts, with how many cards matched each
      const counts = [1, 2, 3].map((k) => cards.filter((c) => c.number === k).length);
      const cw = 54, ch = 34, gap = (R - L - 3 * cw) / 2;
      [1, 2, 3].forEach((k, j) => {
        const x0 = L + j * (cw + gap), y0 = 2;
        svgEl("rect", { x: x0, y: y0, width: cw, height: ch, rx: 4, class: "rule-card" }, chart);
        const slots = k === 1 ? [0] : k === 2 ? [-0.5, 0.5] : [-1, 0, 1];
        for (const sl of slots) {
          const cx = x0 + cw / 2 + sl * RULES.pitch * cw;
          svgEl("rect", { x: cx - 4, y: y0 + 6, width: 8, height: ch - 12, rx: 4, class: "rule-sym" }, chart);
        }
        const t = svgText(chart, x0 + cw / 2, 52, `${counts[j]} card${counts[j] === 1 ? "" : "s"}`, { "text-anchor": "middle", class: "rule-label strong" });
        t.classList.add("rule-fade");
        t.style.animationDelay = Math.min(600, stagger * cards.length) + "ms";
      });
      return;
    }

    if (step.key === "color") {
      // the hue wheel, unrolled, with the three ranges and each card's hue
      const sx = (h) => L + h / 360 * (R - L);
      const grad = svgEl("linearGradient", { id: "hue-grad" }, svgEl("defs", {}, chart));
      for (let h = 0; h <= 360; h += 30) svgEl("stop", { offset: h / 360, "stop-color": `hsl(${h} 75% 52%)` }, grad);
      svgEl("rect", { x: L, y: 16, width: R - L, height: 9, rx: 4.5, fill: "url(#hue-grad)" }, chart);
      const r = RULES.hue;
      for (const v of [r.redBelow, r.greenBelow, r.redFrom]) svgEl("line", { x1: sx(v), x2: sx(v), y1: 12, y2: 29, class: "rule-cut" }, chart);
      svgText(chart, sx((r.redBelow + r.greenBelow) / 2), 44, "green", { "text-anchor": "middle" });
      svgText(chart, sx((r.greenBelow + r.redFrom) / 2), 44, "purple", { "text-anchor": "middle" });
      svgText(chart, sx(r.redBelow / 2), 44, "red", { "text-anchor": "middle" });
      svgText(chart, sx((r.redFrom + 360) / 2), 44, "red", { "text-anchor": "middle" });
      svgText(chart, L, 56, "hue 0°", {});
      svgText(chart, R, 56, "360°", { "text-anchor": "end" });
      cards.forEach((c, i) => marker(chart, sx(c.features.hue), 7, INK[c.color], i * stagger));
      return;
    }

    if (step.key === "shading") {
      // ink inside the symbol, as a share of the ink on its outline
      const sx = (v) => L + Math.min(Math.max(v, 0), 1.05) / 1.05 * (R - L);
      const r = RULES.fill;
      const zones = [[0, r.openBelow, "open"], [r.openBelow, r.solidFrom, "striped"], [r.solidFrom, 1.05, "solid"]];
      zones.forEach(([a, b, name], j) => {
        svgEl("rect", { x: sx(a), y: 16, width: sx(b) - sx(a), height: 9, class: j % 2 ? "rule-zone alt" : "rule-zone" }, chart);
        svgText(chart, (sx(a) + sx(b)) / 2, 44, name, { "text-anchor": "middle" });
      });
      for (const v of [r.openBelow, r.solidFrom]) svgEl("line", { x1: sx(v), x2: sx(v), y1: 12, y2: 29, class: "rule-cut" }, chart);
      svgText(chart, L, 56, "ink inside: 0", {});
      svgText(chart, R, 56, "all", { "text-anchor": "end" });
      cards.forEach((c, i) => marker(chart, sx(c.features.fill), 7, INK[c.color], i * stagger));
      return;
    }

    if (step.key === "shape") {
      // extent (how much of its box the symbol fills) against solidity
      const ex = [0.45, 0.97], so = [0.8, 1.0];
      const sx = (v) => L + 52 + (v - ex[0]) / (ex[1] - ex[0]) * (R - L - 60);
      const sy = (v) => 4 + (so[1] - v) / (so[1] - so[0]) * 40;
      svgEl("rect", { x: sx(ex[0]), y: 2, width: sx(ex[1]) - sx(ex[0]), height: 44, rx: 4, class: "rule-zone" }, chart);
      svgText(chart, L, 16, "solid-", {});
      svgText(chart, L, 27, "ity", {});
      svgText(chart, (sx(ex[0]) + sx(ex[1])) / 2, 57, "extent: share of its box filled", { "text-anchor": "middle" });
      for (const name of SV.SHAPES) {
        const [e, sol] = RULES.shapes[name];
        // name each cluster just to the side of where its cards land
        const side = name === "oval" ? -10 : 10;
        svgText(chart, sx(e) + side, sy(sol) + 4, name, { "text-anchor": side < 0 ? "end" : "start", class: "rule-label strong" });
      }
      cards.forEach((c, i) => marker(chart, sx(c.features.extent), sy(c.features.solidity), INK[c.color], i * stagger));
    }
  }

  /**
   * mode "quick": every step, straight through in QUICK_MS (after every photo).
   * mode "step": slower, pausing at the end of each step for Back / Next.
   */
  const QUICK_MS = 3200;   // how long the quick version after each photo takes

  function animateDetection(mode) {
    stopAnimation();
    const stepping = mode === "step";
    let speed = 0.7;                              // timeline ms per real ms (set below for quick)
    if (!state.image || !state.cards.length) return;
    const layers = weakestAndThreshold(state.image);
    const cards = state.cards.slice(), n = cards.length;
    const outlines = cards.map(symbolOutlines);
    const unit = Math.max(photo.width, photo.height) / 1000;
    const stagger = Math.min(70, 500 / n);      // delay between cards within a step

    // Both versions show every step; the quick one (after every photo) just
    // runs the same timeline much faster, captioned on the photo.
    const STEPS = [
      { key: "grey", ms: 700, text: "Cards are bright in every colour channel" },
      { key: "bw", ms: 1000, text: "Keep only what's brighter than the cut-off" },
      { key: "outline", ms: 900, text: "Find each card's four corners" },
      { key: "number", ms: 1000, text: "Number: which slots the symbols sit in" },
      { key: "shape", ms: 1100, text: "Shape: how it fills its box and outline" },
      { key: "shading", ms: 1100, text: "Shading: how much ink is inside (dashed)" },
      { key: "color", ms: 1100, text: "Colour: where the ink's hue falls" },
      { key: "check", ms: 1100, text: "Drawn over the photo: a misread won't match" },
      { key: "fade", ms: 350, text: "" },
    ];
    STEPS.forEach((st, i) => { st.n = st.text ? i + 1 : 0; });
    let t0 = 0;
    for (const st of STEPS) { st.start = t0; t0 += st.ms; }
    const end = t0;
    if (!stepping) speed = end / QUICK_MS;        // the whole thing in QUICK_MS
    const at = (key) => { const st = STEPS.find((x) => x.key === key); return st ? st.start : Infinity; };
    const traceEach = Math.min(300, 1800 / n), traceGap = (750 - traceEach) / Math.max(1, n - 1);
    const info = { cards, stagger, hist: layers.hist, threshold: layers.threshold };

    let current = null, shown = 0;
    const badges = [];
    $("overlay").innerHTML = "";
    $("replay").hidden = true;
    $("show-drawing").hidden = true;
    // the step-through explains itself in the panel; the quick version just captions the photo
    $("rule").hidden = !stepping;
    $("rule-nav").hidden = !stepping;
    const shownSteps = STEPS.filter((st) => st.n);     // the numbered steps (not the fade)

    /** Badges as they stand at the start of `step`: every earlier attribute's piece, without animation. */
    function rebuildOverlay(step) {
      $("overlay").innerHTML = "";
      badges.length = 0;
      const k = ATTRS.indexOf(step.key);
      if (k <= 0) return;
      cards.forEach((c, i) => {
        badges[i] = makeBadge(c);
        for (const a of ATTRS.slice(0, k)) addBadgePiece(badges[i], c, a, true);
      });
    }

    let t = 0, last = performance.now();
    function jump(to) {
      t = to;
      current = null;    // forces the step to be set up afresh on the next frame
    }
    anim = {
      stepping,
      next() {
        const k = shownSteps.indexOf(current);
        if (k >= shownSteps.length - 1) stopAnimation();
        else jump(shownSteps[k + 1].start);
      },
      back() {
        const k = shownSteps.indexOf(current);
        // first press goes back to the start of this step, unless it has only just begun
        if (t - current.start > 400 / speed || k <= 0) jump(current.start);
        else jump(shownSteps[k - 1].start);
      },
    };

    function frame(now) {
      t += (now - last) * speed;
      last = now;
      // stepping: hold at the end of the step being shown until Next
      if (stepping && current) t = Math.min(t, current.start + current.ms - 1);
      let step = STEPS.find((st) => t >= st.start && t < st.start + st.ms) || STEPS[STEPS.length - 1];
      if (stepping && step.key === "fade") step = STEPS[STEPS.length - 2];
      const local = t - step.start;
      if (step !== current) {
        current = step;
        shown = 0;
        rebuildOverlay(step);
        if (step.key !== "fade") {    // keep the last caption while fading
          if (stepping) drawRule(step, info);
          else showCaption(step.n, step.text);
        }
        if (stepping) {
          const k = shownSteps.indexOf(step);
          $("rule-count").textContent = `${k + 1} of ${shownSteps.length}`;
          $("rule-back").disabled = k === 0 && local < 400;
          $("rule-next").textContent = k === shownSteps.length - 1 ? "Done" : "Next ›";
        }
      }

      ctx.globalAlpha = 1;
      ctx.drawImage(layers.photo, 0, 0);
      if (step.key === "grey" || step.key === "bw") {
        ctx.globalAlpha = ease((t - 150) / 450);
        ctx.drawImage(layers.grey, 0, 0);
        ctx.globalAlpha = ease((t - at("bw") - 250) / 300);
        ctx.drawImage(layers.bw, 0, 0);
      } else {
        // the photo comes back, dimmed, and stays dimmed until the end
        ctx.globalAlpha = 1 - ease((t - at("outline")) / 400);
        ctx.drawImage(layers.bw, 0, 0);
        const fading = step.key === "fade" ? ease(local / step.ms) : 0;
        // undimmed for the check, so the drawing can be compared with the cards
        ctx.globalAlpha = 0.5 * (1 - ease((t - at("check")) / 500));
        ctx.fillStyle = "#000";
        ctx.fillRect(0, 0, photo.width, photo.height);
        ctx.globalAlpha = 1 - fading;
        cards.forEach((c, i) => traceOutline(c.quad, clamp01((t - at("outline") - i * traceGap) / traceEach), unit));

        // symbol boxes from the number step on, fading as the shapes are traced in them;
        // during the shading step, the inner region that is measured, dashed
        if (t >= at("number") && t < at("shading") + at("shading") - at("shape")) {
          const boxes = 1 - ease((t - at("shape") - 300) / (at("shading") - at("shape")));
          cards.forEach((c, i) => {
            const grow = clamp01((t - at("number") - i * stagger) / 250);
            if (!grow) return;
            for (const o of outlines[i]) {
              if (boxes > 0) {
                strokePoly(o.box, grow);
                ctx.save();
                ctx.globalAlpha *= boxes;
                ctx.lineWidth = 2.5 * unit;
                ctx.strokeStyle = "#ffffff";
                ctx.stroke();
                ctx.restore();
              }
              if (step.key === "shading" && local >= i * stagger) {
                strokePoly(o.core, clamp01((local - i * stagger) / 250));
                ctx.save();
                ctx.setLineDash([4 * unit, 3 * unit]);
                ctx.lineWidth = 2 * unit;
                ctx.strokeStyle = "#ffffff";
                ctx.stroke();
                ctx.restore();
              }
            }
          });
        }

        // the reading, built up over the photo: outline, then shading, then colour
        cards.forEach((c, i) => drawReading(c, {
          outline: clamp01((t - at("shape") - i * stagger) / 500),
          pattern: clamp01((t - at("shading") - i * stagger) / 500),
          colour: clamp01((t - at("color") - i * stagger) / 350),
          alpha: 1 - (1 - READING_ALPHA) * fading,
        }));
        ctx.globalAlpha = 1;

        // badges gain a piece per attribute step; at the end, the card drawings pop up
        if (ATTRS.includes(step.key)) {
          while (shown < n && local >= shown * stagger) {
            if (!badges[shown]) badges[shown] = makeBadge(cards[shown]);
            addBadgePiece(badges[shown], cards[shown], step.key);
            shown++;
          }
        }
        if (step.key === "fade") for (const d of $("overlay").children) d.style.opacity = "0";
      }
      if (stepping || t < end) anim.raf = requestAnimationFrame(frame);
      else stopAnimation();
    }
    anim.raf = requestAnimationFrame(frame);
  }

  function stopAnimation() {
    if (!anim) return;
    cancelAnimationFrame(anim.raf);
    anim = null;
    $("overlay").innerHTML = "";
    $("rule").hidden = true;
    $("rule-nav").hidden = true;
    showCaption(0, "");
    ctx.globalAlpha = 1;
    $("replay").hidden = !state.cards.length;
    $("show-drawing").hidden = !state.cards.length;
    draw();
  }

  $("replay").addEventListener("click", (e) => { e.stopPropagation(); animateDetection("step"); });
  // the quick version is skipped by tapping it; the step-through has buttons
  $("rule").addEventListener("click", () => { if (anim && !anim.stepping) stopAnimation(); });
  $("rule-next").addEventListener("click", (e) => { e.stopPropagation(); if (anim) anim.next(); });
  $("rule-back").addEventListener("click", (e) => { e.stopPropagation(); if (anim) anim.back(); });
  $("rule-close").addEventListener("click", (e) => { e.stopPropagation(); stopAnimation(); });
  document.addEventListener("keydown", (e) => {
    if (!anim || !anim.stepping || editor.open) return;
    if (e.key === "ArrowRight" || e.key === " ") { e.preventDefault(); anim.next(); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); anim.back(); }
    else if (e.key === "Escape") stopAnimation();
  });

  // ------------------------------------------------------------- processing
  let worker = null;
  let job = 0;

  /**
   * Run the detector, off the main thread when possible. `getPixels` returns a
   * fresh ImageData each time it is called (the buffer is handed to the worker).
   */
  function detect(getPixels) {
    return new Promise((resolve) => {
      const fallback = () => resolve(SV.detectCards(getPixels()));
      try {
        if (!worker) worker = new Worker("worker.js");
      } catch (err) {
        return setTimeout(fallback, 30);
      }
      const id = ++job;
      const onMessage = (e) => {
        if (e.data.id !== id) return;
        worker.removeEventListener("message", onMessage);
        if (e.data.error) fallback(); else resolve(e.data.cards);
      };
      worker.addEventListener("message", onMessage);
      worker.onerror = () => { worker = null; fallback(); };
      const pixels = getPixels();
      worker.postMessage({ id, data: pixels.data, width: pixels.width, height: pixels.height }, [pixels.data.buffer]);
    });
  }

  async function loadBitmap(source) {
    if (window.createImageBitmap) {
      try {
        return await createImageBitmap(source, { imageOrientation: "from-image" });
      } catch (err) { /* fall through to <img> */ }
    }
    return new Promise((resolve, reject) => {
      const img = new Image();
      const url = URL.createObjectURL(source);
      img.onload = () => { URL.revokeObjectURL(url); resolve(img); };
      img.onerror = () => { URL.revokeObjectURL(url); reject(new Error("could not read that image")); };
      img.src = url;
    });
  }

  async function process(source) {
    $("start").hidden = true;
    $("result").hidden = false;
    $("again").hidden = false;
    stopAnimation();
    $("replay").hidden = true;
    state.cards = []; state.sets = []; state.selected = null; state.revealed = false; state.image = null;
    $("summary").textContent = "";
    $("sets").innerHTML = "";
    $("sets-box").hidden = true; $("show-drawing").hidden = true;
    $("busy").hidden = false;
    try {
      const bitmap = await loadBitmap(source);
      const bw = bitmap.width || bitmap.naturalWidth, bh = bitmap.height || bitmap.naturalHeight;

      // what you see: a modest copy of the photo
      const shown = Math.min(1, SHOW_MAX / Math.max(bw, bh));
      photo.width = Math.round(bw * shown);
      photo.height = Math.round(bh * shown);
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(bitmap, 0, 0, photo.width, photo.height);
      state.image = ctx.getImageData(0, 0, photo.width, photo.height);
      window.scrollTo(0, 0);

      // what the detector sees: the photo's own pixels (it does its own, more
      // careful, shrinking; a browser's quick resize can smear fine stripes)
      const full = Math.min(1, FULL_MAX / Math.max(bw, bh));
      const big = document.createElement("canvas");
      big.width = Math.round(bw * full);
      big.height = Math.round(bh * full);
      const bigCtx = big.getContext("2d", { willReadFrequently: true });
      bigCtx.imageSmoothingQuality = "high";
      bigCtx.drawImage(bitmap, 0, 0, big.width, big.height);
      if (bitmap.close) bitmap.close();
      const cards = await detect(() => bigCtx.getImageData(0, 0, big.width, big.height));
      const k = photo.width / big.width;
      for (const card of cards) card.quad = card.quad.map((p) => [p[0] * k, p[1] * k]);
      big.width = big.height = 0;      // release the memory promptly
      state.cards = cards;
      state.revealed = false; // say how many sets there are, but don't show them until asked
      state.selected = 0;     // once shown, the first set is highlighted
      render();
      $("replay").hidden = !cards.length;
      // a quick run through every step after each photo; the slow
      // step-through is one tap away ("Show the steps")
      if (cards.length && !matchMedia("(prefers-reduced-motion: reduce)").matches) animateDetection("quick");
    } catch (err) {
      $("summary").innerHTML = "Could not read that photo<small>" + String(err.message || err) + "</small>";
    } finally {
      $("busy").hidden = true;
    }
  }

  // ------------------------------------------------------------------ wiring
  for (const id of ["camera", "library"]) {
    $(id).addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      e.target.value = "";
      if (file) process(file);
    });
  }
  $("sample").addEventListener("click", async () => {
    const blob = await (await fetch("sample.jpg")).blob();
    process(blob);
  });
  $("again").addEventListener("click", () => {
    $("result").hidden = true;
    $("again").hidden = true;
    $("start").hidden = false;
  });

  // light / dark toggle (the initial theme is set by a script in <head>)
  const MOON = '<path d="M9.6 1.2a6.8 6.8 0 1 0 5.2 9.9A5.6 5.6 0 0 1 9.6 1.2Z"/>';
  const SUN = '<circle cx="8" cy="8" r="3.2"/><path d="M8 0.5v2M8 13.5v2M0.5 8h2M13.5 8h2M2.7 2.7l1.4 1.4M11.9 11.9l1.4 1.4M2.7 13.3l1.4-1.4M11.9 4.1l1.4-1.4" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>';
  const toggle = $("theme-toggle");
  function showTheme() {
    const dark = document.documentElement.dataset.theme === "dark";
    toggle.querySelector("svg").innerHTML = dark ? SUN : MOON;
    toggle.setAttribute("aria-label", dark ? "Switch to light theme" : "Switch to dark theme");
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.content = getComputedStyle(document.body).backgroundColor;
  }
  toggle.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("theme", next); } catch (e) { /* private mode */ }
    showTheme();
  });
  showTheme();

  // service workers only exist on https (and localhost)
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("sw.js").catch(() => {});
  }

  // for tests and the console
  window.SetFinder = { state, process };
})();
