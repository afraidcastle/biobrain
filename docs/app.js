/* BioBrain portfolio — interaction & canvas visuals (no dependencies) */
(() => {
  const root = document.documentElement;
  root.classList.add('js');
  const reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ---------- theme ---------- */
  const saved = localStorage.getItem('biobrain-theme');
  if (saved === 'light' || saved === 'dark') root.dataset.theme = saved;
  const themeBtn = document.getElementById('themeBtn');
  if (themeBtn) {
    themeBtn.addEventListener('click', () => {
      root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
      localStorage.setItem('biobrain-theme', root.dataset.theme);
    });
  }

  /* ---------- mobile nav ---------- */
  const menuBtn = document.getElementById('menuBtn');
  const nav = document.getElementById('nav');
  if (menuBtn && nav) {
    menuBtn.addEventListener('click', () => {
      const open = nav.classList.toggle('open');
      menuBtn.setAttribute('aria-expanded', String(open));
    });
    nav.querySelectorAll('a').forEach(a => a.addEventListener('click', () => {
      nav.classList.remove('open');
      menuBtn.setAttribute('aria-expanded', 'false');
    }));
  }

  /* ---------- reveal on scroll ---------- */
  const reveals = [...document.querySelectorAll('.reveal')];
  if ('IntersectionObserver' in window && !reduce) {
    const io = new IntersectionObserver((entries) => {
      entries.forEach(e => {
        if (e.isIntersecting) {
          e.target.classList.add('in');
          io.unobserve(e.target);
        }
      });
    }, { threshold: 0.12, rootMargin: '0px 0px -40px 0px' });
    reveals.forEach(el => io.observe(el));
  } else {
    reveals.forEach(el => el.classList.add('in'));
  }

  /* ---------- architecture memory tiles (SVG) ---------- */
  const tiles = document.getElementById('memoryTiles');
  if (tiles) {
    const ns = 'http://www.w3.org/2000/svg';
    const cols = 12, rows = 7, cell = 11, gap = 4;
    let seed = 7;
    const rnd = () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const rect = document.createElementNS(ns, 'rect');
        rect.setAttribute('x', 46 + c * (cell + gap));
        rect.setAttribute('y', 156 + r * (cell + gap));
        rect.setAttribute('width', cell);
        rect.setAttribute('height', cell);
        rect.setAttribute('rx', 2.5);
        const v = rnd();
        if (v < 0.13) {
          rect.setAttribute('fill', '#67f0c4');
          rect.setAttribute('opacity', (0.55 + rnd() * 0.45).toFixed(2));
        } else if (v < 0.19) {
          rect.setAttribute('fill', '#8ba8ff');
          rect.setAttribute('opacity', '0.8');
        } else if (v < 0.23) {
          rect.setAttribute('fill', '#ffcf7a');
          rect.setAttribute('opacity', '0.8');
        } else {
          rect.setAttribute('fill', '#1b2b4c');
          rect.setAttribute('opacity', '0.7');
        }
        tiles.appendChild(rect);
      }
    }
  }

  /* ---------- hero SDR canvas ---------- */
  const canvas = document.getElementById('sdrCanvas');
  if (canvas) {
    const ctx = canvas.getContext('2d');
    let W = 0, H = 0, dpr = 1, t = 0, raf = 0;
    const cols = 24, rows = 13;
    // fixed sparse pattern: ~16% active
    let seed = 1337;
    const rnd = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296;
    const cells = [];
    for (let y = 0; y < rows; y++) {
      for (let x = 0; x < cols; x++) {
        cells.push({ x, y, on: rnd() < 0.16, phase: rnd() * Math.PI * 2, kind: rnd() < 0.72 ? 'teal' : (rnd() < 0.6 ? 'blue' : 'amber') });
      }
    }
    function resize() {
      const rect = canvas.getBoundingClientRect();
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      W = Math.max(280, Math.round(rect.width));
      H = Math.round(W * 360 / 640);
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      draw();
    }
    function draw() {
      if (!W || !H) return;
      const bg = ctx.createLinearGradient(0, 0, W, H);
      bg.addColorStop(0, '#060b15');
      bg.addColorStop(0.55, '#081120');
      bg.addColorStop(1, '#0a1428');
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, W, H);

      const padX = 22, padY = 20;
      const gw = W - padX * 2, gh = H - padY * 2;
      const cw = gw / cols, ch = gh / rows;
      const gap = Math.max(2, Math.min(4, cw * 0.18));

      // subtle grid tick marks
      ctx.fillStyle = 'rgba(130,160,220,0.10)';
      for (let x = 0; x <= cols; x++) ctx.fillRect(padX + x * cw, padY, 1, gh);
      for (let y = 0; y <= rows; y++) ctx.fillRect(padX, padY + y * ch, gw, 1);

      // active links (sparse)
      ctx.lineWidth = 1;
      const act = cells.filter(c => c.on);
      for (let i = 0; i < act.length - 1; i++) {
        const a = act[i], b = act[(i * 7 + 3) % act.length];
        if (a === b) continue;
        const ax = padX + (a.x + 0.5) * cw, ay = padY + (a.y + 0.5) * ch;
        const bx = padX + (b.x + 0.5) * cw, by = padY + (b.y + 0.5) * ch;
        const alpha = 0.05 + 0.06 * (0.5 + 0.5 * Math.sin(t * 0.02 + a.phase));
        ctx.strokeStyle = `rgba(103,240,196,${alpha.toFixed(3)})`;
        ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
      }

      // cells
      for (const c of cells) {
        const x = padX + c.x * cw + gap / 2;
        const y = padY + c.y * ch + gap / 2;
        const w = cw - gap, h = ch - gap;
        const r = Math.min(4.5, w * 0.22);
        if (!c.on) {
          ctx.fillStyle = 'rgba(34,54,96,0.42)';
          roundRect(x, y, w, h, r); ctx.fill();
          continue;
        }
        const pulse = 0.55 + 0.45 * (0.5 + 0.5 * Math.sin(t * 0.035 + c.phase));
        const base = c.kind === 'teal' ? [103, 240, 196] : c.kind === 'blue' ? [139, 168, 255] : [255, 207, 122];
        ctx.shadowColor = `rgba(${base[0]},${base[1]},${base[2]},${(0.55 * pulse).toFixed(2)})`;
        ctx.shadowBlur = 12 * pulse;
        ctx.fillStyle = `rgba(${base[0]},${base[1]},${base[2]},${(0.5 + 0.5 * pulse).toFixed(2)})`;
        roundRect(x, y, w, h, r); ctx.fill();
        ctx.shadowBlur = 0;
      }

      // scan line
      const sx = padX + ((t * 0.9) % gw);
      const scan = ctx.createLinearGradient(sx - 42, 0, sx + 42, 0);
      scan.addColorStop(0, 'rgba(103,240,196,0)');
      scan.addColorStop(0.5, 'rgba(103,240,196,0.10)');
      scan.addColorStop(1, 'rgba(103,240,196,0)');
      ctx.fillStyle = scan;
      ctx.fillRect(sx - 42, padY, 84, gh);

      // corner labels
      ctx.fillStyle = 'rgba(160,180,220,0.48)';
      ctx.font = '10px ui-monospace, Menlo, Consolas, monospace';
      ctx.fillText('64-of-512 active', padX, H - 6);
      ctx.textAlign = 'right';
      ctx.fillText('d = 512', W - padX, H - 6);
      ctx.textAlign = 'left';
    }
    function roundRect(x, y, w, h, r) {
      ctx.beginPath();
      ctx.moveTo(x + r, y);
      ctx.arcTo(x + w, y, x + w, y + h, r);
      ctx.arcTo(x + w, y + h, x, y + h, r);
      ctx.arcTo(x, y + h, x, y, r);
      ctx.arcTo(x, y, x + w, y, r);
      ctx.closePath();
    }
    function tick() {
      t += 1;
      draw();
      raf = requestAnimationFrame(tick);
    }
    resize();
    window.addEventListener('resize', resize);
    if (!reduce) tick();
  }

  /* ---------- memory gate demo ---------- */
  const gateDemo = document.getElementById('gateDemo');
  if (gateDemo) {
    const scenes = {
      mem: { sim: 0.72, gate: 0.96, gateLabel: '96% open', text: 'High similarity. Memory prior is trusted and added sharply to the base logits — in-store NLL drops from 4.09 to ~1.32.' },
      unseen: { sim: 0.41, gate: 0.04, gateLabel: 'closed', text: 'Well below threshold. The gate closes and the base cortex answers alone: unseen NLL is preserved (3.653 → 3.657 with per-token gating).' },
      mix: { sim: 0.53, gate: 0.51, gateLabel: 'threshold', text: 'Boundary case. Prompt-mean TPR-0.85 calibration decides here; on real cloze prompts per-token similarity overlaps (0.417 memory vs 0.414 unseen), so the gate must stay task-shaped.' }
    };
    const simBar = document.getElementById('simBar');
    const gateBar = document.getElementById('gateBar');
    const simVal = document.getElementById('simVal');
    const gateVal = document.getElementById('gateVal');
    const gateText = document.getElementById('gateText');
    function setScene(key) {
      const s = scenes[key];
      simBar.style.width = Math.round(s.sim * 100) + '%';
      gateBar.style.width = Math.round(s.gate * 100) + '%';
      simVal.textContent = s.sim.toFixed(2);
      gateVal.textContent = s.gateLabel;
      gateText.textContent = s.text;
      gateDemo.querySelectorAll('.chip').forEach(c => c.classList.toggle('active', c.dataset.scene === key));
    }
    gateDemo.querySelectorAll('.chip').forEach(c => c.addEventListener('click', () => setScene(c.dataset.scene)));
    setScene('mem');
  }
})();
