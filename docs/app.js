/* Set Finder: the page logic. The vision lives in setvision.js. */
(function () {
  "use strict";

  const SV = window.SetVision;
  const $ = (id) => document.getElementById(id);
  const INK = { red: "#e5352b", green: "#1a9e4b", purple: "#6a3fa0" };
  // outline colours for the sets (chosen to stay distinct on a photo)
  const HIGHLIGHT = "#2f81f7";   // outline of the highlighted set on the photo

  const SHOW_MAX = 1600;   // longest side of the photo as displayed
  const FULL_MAX = 4096;   // longest side handed to the detector (canvas size limits on phones)

  // revealed: whether the sets are shown, or only how many there are
  const state = { cards: [], sets: [], selected: null, revealed: false, image: null };

  // ---------------------------------------------------------- card drawings
  /** Outline of a squiggle in a 40 x 80 box (same curve as tests/make_assets.py). */
  const SQUIGGLE = (function () {
    const n = 48, amp = 6.5, r = 11.5, left = [], right = [];
    for (let i = 0; i <= n; i++) {
      const t = i / n, y = 12 + 56 * t, x = 20 + amp * Math.sin(2 * Math.PI * t);
      const dx = amp * 2 * Math.PI * Math.cos(2 * Math.PI * t), dy = 56, L = Math.hypot(dx, dy);
      right.push([x + r * dy / L, y - r * dx / L]);
      left.push([x - r * dy / L, y + r * dx / L]);
    }
    const cap = (a, b) => {
      const cx = (a[0] + b[0]) / 2, cy = (a[1] + b[1]) / 2, a0 = Math.atan2(a[1] - cy, a[0] - cx), out = [];
      for (let k = 1; k < 12; k++) out.push([cx + r * Math.cos(a0 + Math.PI * k / 12), cy + r * Math.sin(a0 + Math.PI * k / 12)]);
      return out;
    };
    const pts = right.concat(cap(right[n], left[n]), left.slice().reverse(), cap(left[0], right[0]));
    return pts.map((p) => p[0].toFixed(1) + "," + p[1].toFixed(1)).join(" ");
  })();

  function symbolMarkup(card) {
    const ink = INK[card.color];
    const fill = card.shading === "solid" ? ink : card.shading === "striped" ? `url(#stripe-${card.color})` : "#fff";
    const paint = `fill="${fill}" stroke="${ink}" stroke-width="3.5" stroke-linejoin="round"`;
    if (card.shape === "diamond") return `<polygon points="20,3 37,40 20,77 3,40" ${paint}/>`;
    if (card.shape === "oval") return `<rect x="5" y="3" width="30" height="74" rx="15" ${paint}/>`;
    return `<polygon points="${SQUIGGLE}" ${paint}/>`;
  }

  /** An SVG drawing of a card, 150 x 100. */
  function cardSVG(card) {
    const scale = 0.72, w = 40 * scale, gap = 9;
    const total = card.number * w + (card.number - 1) * gap;
    let symbols = "";
    for (let i = 0; i < card.number; i++) {
      const x = (150 - total) / 2 + i * (w + gap), y = (100 - 80 * scale) / 2;
      symbols += `<g transform="translate(${x.toFixed(1)} ${y.toFixed(1)}) scale(${scale})">${symbolMarkup(card)}</g>`;
    }
    return `<svg class="card" viewBox="0 0 150 100" role="img" aria-label="${SV.cardName(card)}">` +
      `<rect class="face" x="1" y="1" width="148" height="98" rx="9"/>${symbols}</svg>`;
  }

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
    const summary = $("summary"), sets = $("sets"), cards = $("cards");

    if (!state.cards.length) {
      summary.innerHTML = "No cards found<small>Try again with the cards on a darker, plain surface, " +
        "all fully in the frame and not touching.</small>";
    } else if (!state.sets.length) {
      summary.innerHTML = `No sets among ${plural(state.cards.length, "card")}<small>` +
        "If the cards below look right, deal three more.</small>";
    } else {
      summary.innerHTML = `${plural(state.sets.length, "set")} among ${plural(state.cards.length, "card")}`;
    }
    const tip = $("sets-box").querySelector("small");
    tip.textContent = !state.revealed ? (state.sets.length > 1 ? "Can you find them?" : "Can you find it?")
      : state.sets.length > 1 ? "Tap one to show it on the photo" : "Shown on the photo";
    $("hide-sets").hidden = !state.revealed;
    $("sets-box").hidden = !state.sets.length;
    $("cards-box").hidden = !state.cards.length;
    $("set-count").textContent = state.sets.length;
    $("card-count").textContent = state.cards.length;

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

    cards.innerHTML = "";
    state.cards.forEach((card, i) => {
      const b = document.createElement("button");
      b.className = "card-button";
      b.innerHTML = cardSVG(card);
      b.addEventListener("click", () => openEditor(i));
      cards.appendChild(b);
    });
    draw();
  }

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
    if (anim) { stopAnimation(); return; }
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
  // weakest colour channel -> threshold -> card outlines -> what it read.
  let anim = null;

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
    const photoCanvas = toCanvas(image);
    return { photo: photoCanvas, grey: toCanvas(grey), bw: toCanvas(bw) };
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
    if (!text) { c.hidden = true; return; }
    c.hidden = false;
    const html = `<span class="n">${n}</span>${text}`;
    if (c.innerHTML !== html) c.innerHTML = html;
  }

  function popCard(card) {
    const map = photoToStage();
    const q = card.quad.map(map);
    const cx = q.reduce((s, p) => s + p[0], 0) / 4, cy = q.reduce((s, p) => s + p[1], 0) / 4;
    const w = Math.hypot(q[1][0] - q[0][0], q[1][1] - q[0][1]), h = Math.hypot(q[2][0] - q[1][0], q[2][1] - q[1][1]);
    let angle = Math.atan2(q[1][1] - q[0][1], q[1][0] - q[0][0]) * 180 / Math.PI;
    if (angle > 90) angle -= 180;
    if (angle <= -90) angle += 180;
    const d = document.createElement("div");
    d.className = "pop";
    d.style.width = w + "px";
    d.style.height = h + "px";
    d.style.transform = `translate(${cx - w / 2}px, ${cy - h / 2}px) rotate(${angle}deg)`;
    d.innerHTML = cardSVG(card);
    $("overlay").appendChild(d);
  }

  /** Draw card i's outline, traced a fraction f of the way round, with corners once complete. */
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

  function animateDetection() {
    stopAnimation();
    if (!state.image || !state.cards.length) return;
    const layers = weakestAndThreshold(state.image);
    const cards = state.cards.slice(), n = cards.length;
    const unit = Math.max(photo.width, photo.height) / 1000;
    // timeline, in milliseconds
    const T = { grey: 300, bw: 1100, outline: 1700, read: 1700 + 1200 + 150, fade: 0, end: 0 };
    const traceEach = Math.min(380, 1200 / n * 2), traceGap = (1200 - traceEach) / Math.max(1, n - 1);
    const popGap = Math.min(160, 1100 / n);
    T.fade = T.read + popGap * n + 700;
    T.end = T.fade + 450;
    let popped = 0;
    $("overlay").innerHTML = "";
    $("replay").hidden = true;
    const start = performance.now();

    function frame(now) {
      const t = now - start;
      ctx.globalAlpha = 1;
      if (t < T.outline) {
        // photo -> weakest channel -> black and white
        ctx.drawImage(layers.photo, 0, 0);
        ctx.globalAlpha = ease((t - T.grey) / 600);
        ctx.drawImage(layers.grey, 0, 0);
        ctx.globalAlpha = ease((t - T.bw) / 350);
        ctx.drawImage(layers.bw, 0, 0);
        ctx.globalAlpha = 1;
        if (t < T.bw) showCaption(1, "Cards are bright in every colour channel");
        else showCaption(2, "Keep only the whitest parts");
      } else {
        // the photo comes back, dimmed, and each card is outlined in turn
        ctx.drawImage(layers.photo, 0, 0);
        ctx.globalAlpha = 1 - ease((t - T.outline) / 400);
        ctx.drawImage(layers.bw, 0, 0);
        const dim = t < T.fade ? 0.45 : 0.45 * (1 - ease((t - T.fade) / 400));
        ctx.globalAlpha = dim;
        ctx.fillStyle = "#000";
        ctx.fillRect(0, 0, photo.width, photo.height);
        ctx.globalAlpha = t < T.fade ? 1 : 1 - ease((t - T.fade) / 400);
        cards.forEach((c, i) => traceOutline(c.quad, clamp01((t - T.outline - i * traceGap) / traceEach), unit));
        ctx.globalAlpha = 1;
        if (t < T.read) showCaption(3, "Find each card's four corners");
        else if (t < T.fade) showCaption(4, "Flatten each card and read it");
        else showCaption(0, "");
        while (popped < n && t >= T.read + popped * popGap) popCard(cards[popped++]);
        if (t >= T.fade) for (const d of $("overlay").children) d.style.opacity = "0";
      }
      if (t < T.end) anim.raf = requestAnimationFrame(frame);
      else stopAnimation();
    }
    anim = { raf: requestAnimationFrame(frame) };
  }

  function stopAnimation() {
    if (!anim) return;
    cancelAnimationFrame(anim.raf);
    anim = null;
    $("overlay").innerHTML = "";
    showCaption(0, "");
    ctx.globalAlpha = 1;
    $("replay").hidden = !state.cards.length;
    draw();
  }

  $("replay").addEventListener("click", (e) => { e.stopPropagation(); animateDetection(); });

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
    $("sets").innerHTML = ""; $("cards").innerHTML = "";
    $("sets-box").hidden = true; $("cards-box").hidden = true;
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
      if (cards.length && !matchMedia("(prefers-reduced-motion: reduce)").matches) animateDetection();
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
