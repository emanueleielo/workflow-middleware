/* ============================================================================
   deep_research — GraphView: reusable SVG graph with its own render loop.
   Layout-agnostic. Each variant supplies a layout() + options.
   Handles: smooth viewBox auto-fit, edge draw-in, pulses, traveling sparks,
   hover labels + lineage highlight, selection.
   ============================================================================ */
(function (global) {
  "use strict";
  const SVGNS = "http://www.w3.org/2000/svg";
  const el = (n, a) => { const e = document.createElementNS(SVGNS, n); if (a) for (const k in a) e.setAttribute(k, a[k]); return e; };
  const lerp = (a, b, t) => a + (b - a) * t;

  class GraphView {
    constructor(svg, opts) {
      this.svg = svg;
      this.opts = Object.assign({
        layout: () => ({ x: 0, y: 0 }),
        radius: (n) => (this.isAnchor(n) ? 22 : 15),
        isAnchor: null,            // optional (n) => bool; overrides the default kind check
        labelMode: "anchors",      // 'always' | 'anchors' | 'hover'
        flow: "vertical",          // 'vertical' | 'horizontal'
        pad: 90,
        sparks: true,
        onSelect: () => {},
        onHover: () => {},
      }, opts || {});
      this.svg.setAttribute("preserveAspectRatio", "xMidYMid meet");
      this.gEdges = el("g", { class: "edges" });
      this.gNodes = el("g", { class: "nodes" });
      this.svg.appendChild(this.gEdges);
      this.svg.appendChild(this.gNodes);
      this.nodeEls = {};
      this.edgeEls = {};
      this.pos = {};       // smoothed positions
      this.vb = null;      // smoothed viewBox
      this.vm = null;
      this.hover = null;
      this.selected = null;
      this._timer = null;
      this._loop = this._loop.bind(this);
      this._timer = setInterval(this._loop, 1000 / 32);
    }

    isAnchor(n) { return this.opts.isAnchor ? !!this.opts.isAnchor(n) : (n.kind === "scope" || n.kind === "verify" || n.kind === "synthesize"); }

    update(vm) { this.vm = vm; this._loop(); }
    select(id) { this.selected = id; }
    clearSelect() { this.selected = null; }

    destroy() { if (this._timer) clearInterval(this._timer); }

    _loop() {
      if (!this.vm) return;
      const vm = this.vm;
      const targets = {};
      vm.visible.forEach((n) => { targets[n.id] = this.opts.layout(n, vm); });

      // smooth positions
      vm.visible.forEach((n) => {
        const t = targets[n.id];
        if (!this.pos[n.id]) this.pos[n.id] = { x: t.x, y: t.y };
        else { this.pos[n.id].x = lerp(this.pos[n.id].x, t.x, 0.18); this.pos[n.id].y = lerp(this.pos[n.id].y, t.y, 0.18); }
      });

      // bbox + viewBox auto-fit
      let minx = Infinity, miny = Infinity, maxx = -Infinity, maxy = -Infinity;
      vm.visible.forEach((n) => {
        const p = this.pos[n.id]; const r = this.opts.radius(n) + 46;
        minx = Math.min(minx, p.x - r); miny = Math.min(miny, p.y - r);
        maxx = Math.max(maxx, p.x + r); maxy = Math.max(maxy, p.y + r);
      });
      if (minx === Infinity) { minx = 0; miny = 0; maxx = 100; maxy = 100; }
      const pad = this.opts.pad;
      const tvb = { x: minx - pad, y: miny - pad, w: (maxx - minx) + pad * 2, h: (maxy - miny) + pad * 2 };
      if (!this.vb) this.vb = Object.assign({}, tvb);
      else { for (const k in tvb) this.vb[k] = lerp(this.vb[k], tvb[k], 0.10); }
      this.svg.setAttribute("viewBox", `${this.vb.x} ${this.vb.y} ${Math.max(1, this.vb.w)} ${Math.max(1, this.vb.h)}`);

      // adjacency for hover highlight
      const adj = new Set();
      if (this.hover) vm.edges.forEach((e) => { if (e.from === this.hover || e.to === this.hover) adj.add(e.from + ">" + e.to); });

      const byId = {};
      vm.visible.forEach((n) => { byId[n.id] = n; });

      // ---- edges ----
      const seen = {};
      vm.edges.forEach((e) => {
        const key = e.from + ">" + e.to;
        seen[key] = 1;
        const a0 = this.pos[e.from], b0 = this.pos[e.to];
        if (!a0 || !b0) return;
        const nf = byId[e.from], nt = byId[e.to];
        const ra = (nf ? this.opts.radius(nf) : 14) + 5;
        const rb = (nt ? this.opts.radius(nt) : 14) + 7;
        const { a, b } = this._trim(a0, b0, ra, rb);
        const pts = this._pathPts(a, b);          // full cubic [P0,P1,P2,P3]
        const fullD = this._toPath(pts);
        const grow = Math.max(0, Math.min(1, e.draw));
        const d = grow >= 0.999 ? fullD : this._toPath(this._splitCubic(pts, grow));
        let g = this.edgeEls[key];
        if (!g) {
          g = el("g", { class: "edge" });
          const base = el("path", { class: "ebase", fill: "none" });
          const spark = el("circle", { class: "espark", r: 2.4 });
          g.appendChild(base); g.appendChild(spark);
          this.gEdges.appendChild(g);
          this.edgeEls[key] = g;
        }
        const base = g.firstChild;
        base.setAttribute("d", d);
        // fade the whole edge with the appearance of its endpoints — kills
        // long lines reaching toward a node that's still barely forming.
        const fade = Math.min(nf ? nf.appear : 1, nt ? nt.appear : 1);
        g.style.opacity = Math.max(0, Math.min(1, (fade - 0.12) / 0.55)).toFixed(3);
        g.classList.toggle("active", !!e.active);
        g.classList.toggle("dim", !!this.hover && !adj.has(key));
        g.classList.toggle("hi", !!this.hover && adj.has(key));
        const spark = g.lastChild;
        if (this.opts.sparks && e.active) {
          spark.style.display = "";
          spark.style.offsetPath = `path('${fullD}')`;
          spark.style.offsetRotate = "0deg";
        } else spark.style.display = "none";
      });
      for (const k in this.edgeEls) if (!seen[k]) { this.edgeEls[k].remove(); delete this.edgeEls[k]; }

      // ---- nodes ----
      const nseen = {};
      vm.visible.forEach((n) => {
        nseen[n.id] = 1;
        const p = this.pos[n.id];
        const r = this.opts.radius(n);
        let g = this.nodeEls[n.id];
        if (!g) {
          g = el("g", { class: "gnode" });
          g.appendChild(el("circle", { class: "pulse p1" }));
          g.appendChild(el("circle", { class: "pulse p2" }));
          g.appendChild(el("circle", { class: "form" }));
          g.appendChild(el("circle", { class: "ring" }));
          g.appendChild(el("circle", { class: "core", r: 3 }));
          const lab = el("text", { class: "label", "text-anchor": "middle" });
          const sub = el("text", { class: "sublabel", "text-anchor": "middle" });
          const tok = el("text", { class: "tok", "text-anchor": "middle" });
          g.appendChild(lab); g.appendChild(sub); g.appendChild(tok);
          g.style.cursor = "pointer";
          g.addEventListener("mouseenter", () => { this.hover = n.id; this.opts.onHover(this._node(n.id)); });
          g.addEventListener("mouseleave", () => { if (this.hover === n.id) { this.hover = null; this.opts.onHover(null); } });
          g.addEventListener("click", (ev) => { ev.stopPropagation(); this.opts.onSelect(this._node(n.id)); });
          this.gNodes.appendChild(g);
          this.nodeEls[n.id] = g;
        }
        // Eased entrance: a new node grows + fades in (cubic ease-out) instead
        // of popping at full size. Scaling happens around the node centre (the
        // group's children sit at 0,0), applied AFTER the translate.
        const ap = n.appear >= 1 ? 1 : 1 - Math.pow(1 - n.appear, 3);
        const scale = 0.55 + 0.45 * ap;
        g.setAttribute("transform", `translate(${p.x.toFixed(2)} ${p.y.toFixed(2)}) scale(${scale.toFixed(3)})`);
        g.setAttribute("data-status", n.status);
        g.setAttribute("data-kind", n.kind);
        g.classList.toggle("selected", this.selected === n.id);
        g.classList.toggle("hovered", this.hover === n.id);
        g.classList.toggle("dim", !!this.hover && this.hover !== n.id && !this._linked(n.id));
        g.style.opacity = Math.max(0.001, ap);
        const ring = g.querySelector(".ring");
        ring.setAttribute("r", r);
        g.querySelector(".form").setAttribute("r", r);
        g.querySelector(".p1").setAttribute("r", r);
        g.querySelector(".p2").setAttribute("r", r);
        // labels
        const showLabel = this.opts.labelMode === "always"
          || (this.opts.labelMode === "anchors" && this.isAnchor(n))
          || this.hover === n.id || this.selected === n.id;
        const lab = g.querySelector(".label");
        lab.textContent = n.label;
        lab.setAttribute("y", r + 18);
        lab.style.opacity = showLabel ? 1 : 0;
        const sub = g.querySelector(".sublabel");
        if (n.sub && (this.isAnchor(n) || this.hover === n.id)) { sub.textContent = n.sub; sub.setAttribute("y", r + 32); sub.style.opacity = showLabel ? 0.7 : 0; }
        else sub.style.opacity = 0;
        const tok = g.querySelector(".tok");
        if (n.kind !== "orchestrator" && n.tokensNow > 0 && (n.status === "active")) {
          tok.textContent = "+" + n.tokensNow.toLocaleString();
          tok.setAttribute("y", -r - 9);
          tok.style.opacity = 1;
        } else tok.style.opacity = 0;
      });
      for (const k in this.nodeEls) if (!nseen[k]) { this.nodeEls[k].remove(); delete this.nodeEls[k]; }
    }

    _linked(id) {
      if (!this.vm) return false;
      return this.vm.edges.some((e) => (e.from === this.hover && e.to === id) || (e.to === this.hover && e.from === id));
    }
    _node(id) { return this.vm ? this.vm.visible.find((n) => n.id === id) : null; }

    _trim(a, b, ra, rb) {
      const dx = b.x - a.x, dy = b.y - a.y;
      const len = Math.hypot(dx, dy) || 1;
      const ux = dx / len, uy = dy / len;
      // don't let trimming invert a very short edge
      const cap = Math.max(0, (len - 2) / 2);
      const ta = Math.min(ra, cap), tb = Math.min(rb, cap);
      return { a: { x: a.x + ux * ta, y: a.y + uy * ta }, b: { x: b.x - ux * tb, y: b.y - uy * tb } };
    }

    // control points for the cubic [P0,P1,P2,P3] given flow direction
    _pathPts(a, b) {
      if (this.opts.flow === "straight") {
        return [a, { x: a.x + (b.x - a.x) / 3, y: a.y + (b.y - a.y) / 3 },
                   { x: a.x + (b.x - a.x) * 2 / 3, y: a.y + (b.y - a.y) * 2 / 3 }, b];
      }
      if (this.opts.flow === "horizontal") {
        const mx = (a.x + b.x) / 2;
        return [a, { x: mx, y: a.y }, { x: mx, y: b.y }, b];
      }
      const my = (a.y + b.y) / 2;
      return [a, { x: a.x, y: my }, { x: b.x, y: my }, b];
    }

    _toPath(p) {
      return `M ${p[0].x.toFixed(2)} ${p[0].y.toFixed(2)} C ${p[1].x.toFixed(2)} ${p[1].y.toFixed(2)} ${p[2].x.toFixed(2)} ${p[2].y.toFixed(2)} ${p[3].x.toFixed(2)} ${p[3].y.toFixed(2)}`;
    }

    // De Casteljau split — returns the sub-curve [0, t] of cubic p, so the
    // edge physically GROWS from parent to its moving tip with no dash gaps.
    _splitCubic(p, t) {
      const L = (u, v) => ({ x: u.x + (v.x - u.x) * t, y: u.y + (v.y - u.y) * t });
      const ab = L(p[0], p[1]), bc = L(p[1], p[2]), cd = L(p[2], p[3]);
      const abc = L(ab, bc), bcd = L(bc, cd);
      const abcd = L(abc, bcd);
      return [p[0], ab, abc, abcd];
    }
  }

  global.GraphView = GraphView;
})(window);
