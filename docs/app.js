/* biobrain — tiny indie-web page interactions. No dependencies, no animation loops. */
(() => {
  const root = document.documentElement;

  /* theme */
  const saved = localStorage.getItem('biobrain-theme');
  if (saved === 'dark' || saved === 'light') root.dataset.theme = saved;
  const themeBtn = document.getElementById('themeBtn');
  function syncThemeBtn() {
    if (!themeBtn) return;
    themeBtn.textContent = root.dataset.theme === 'dark' ? '[light]' : '[dark]';
  }
  syncThemeBtn();
  if (themeBtn) {
    themeBtn.addEventListener('click', () => {
      root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
      localStorage.setItem('biobrain-theme', root.dataset.theme);
      syncThemeBtn();
    });
  }

  /* small memory-gate demo */
  const gateBox = document.querySelector('.gate-box');
  if (gateBox) {
    const scenes = {
      mem: {
        sim: 0.72, gate: 0.96, simLabel: '0.72', gateLabel: '96%',
        text: 'High similarity. The memory prior is trusted and added sharply to the base logits — in-store NLL drops from 4.09 to ~1.32.'
      },
      unseen: {
        sim: 0.41, gate: 0.04, simLabel: '0.41', gateLabel: '4%',
        text: 'Well below threshold. The gate closes and the base cortex answers alone: unseen NLL is preserved (3.653 → 3.657 with per-token gating).'
      },
      ambiguous: {
        sim: 0.60, gate: 0.86, simLabel: '0.60', gateLabel: '86%',
        text: 'Right around the threshold. A prompt-mean TPR-0.85 calibration decides whether the memory prior earns its place; the boundary is noisy on purpose.'
      }
    };
    const simBar = document.getElementById('simBar');
    const gateBar = document.getElementById('gateBar');
    const simVal = document.getElementById('simVal');
    const gateVal = document.getElementById('gateVal');
    const gateText = document.getElementById('gateText');
    const btns = [...gateBox.querySelectorAll('.gate-btn')];

    function setScene(name) {
      const s = scenes[name] || scenes.mem;
      btns.forEach(b => b.classList.toggle('active', b.dataset.scene === name));
      if (simBar) simBar.style.width = Math.round(s.sim * 100) + '%';
      if (gateBar) gateBar.style.width = Math.round(s.gate * 100) + '%';
      if (simVal) simVal.textContent = s.simLabel;
      if (gateVal) gateVal.textContent = s.gateLabel;
      if (gateText) gateText.textContent = s.text;
    }
    btns.forEach(b => b.addEventListener('click', () => setScene(b.dataset.scene)));
    setScene('mem');
  }
})();
