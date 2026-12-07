/*
 * Drawing Set cards as SVG, shared by the app and the "How it works" page.
 * The page must also contain the stripe <pattern>s (#stripe-red, -green, -purple).
 */
(function () {
  "use strict";

  const INK = { red: "#e5352b", green: "#1a9e4b", purple: "#6a3fa0" };

  /** Outline of a squiggle in a 40 x 80 box (same curve as tests/make_assets.py). */
  const SQUIGGLE_POINTS = (function () {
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
    return right.concat(cap(right[n], left[n]), left.slice().reverse(), cap(left[0], right[0]));
  })();
  const SQUIGGLE = SQUIGGLE_POINTS.map((p) => p[0].toFixed(1) + "," + p[1].toFixed(1)).join(" ");

  /** One symbol, in a 40 x 80 box. */
  function symbolMarkup(card) {
    const ink = INK[card.color];
    const fill = card.shading === "solid" ? ink : card.shading === "striped" ? `url(#stripe-${card.color})` : "#fff";
    const paint = `fill="${fill}" stroke="${ink}" stroke-width="3.5" stroke-linejoin="round"`;
    if (card.shape === "diamond") return `<polygon points="20,3 37,40 20,77 3,40" ${paint}/>`;
    if (card.shape === "oval") return `<rect x="5" y="3" width="30" height="74" rx="15" ${paint}/>`;
    return `<polygon points="${SQUIGGLE}" ${paint}/>`;
  }

  const cardName = (c) => `${c.number} ${c.shading} ${c.color} ${c.shape}${c.number === 1 ? "" : "s"}`;

  /** An SVG drawing of a card, 150 x 100. */
  function cardSVG(card) {
    const scale = 0.72, w = 40 * scale, gap = 9;
    const total = card.number * w + (card.number - 1) * gap;
    let symbols = "";
    for (let i = 0; i < card.number; i++) {
      const x = (150 - total) / 2 + i * (w + gap), y = (100 - 80 * scale) / 2;
      symbols += `<g transform="translate(${x.toFixed(1)} ${y.toFixed(1)}) scale(${scale})">${symbolMarkup(card)}</g>`;
    }
    return `<svg class="card" viewBox="0 0 150 100" role="img" aria-label="${cardName(card)}">` +
      `<rect class="face" x="1" y="1" width="148" height="98" rx="9"/>${symbols}</svg>`;
  }

  window.SetCards = { INK, SQUIGGLE_POINTS, symbolMarkup, cardSVG, cardName };
})();
