/* biobrain — blog index + automatic prev/next paging.
 * To add a post: prepend an entry to BIOBRAIN_BLOGS (newest first) and drop
 * <nav class="blog-pager" id="blogPagerTop"></nav> at the top and
 * <nav class="blog-pager" id="blogPagerBottom"></nav> at the bottom of the page,
 * then include this script. No build step; links are derived from the array.
 */
window.BIOBRAIN_BLOGS = [
  {
    file: 'blog-2026-12-27-selective-memory-tokens.html',
    date: '2026-12-27',
    title: 'A readout that finally works, and where it breaks',
    summary: 'E8/E8b isolate the engram-bank harm to the additive readout; E10/E10b replace it with selective attention-read memory tokens and clean language health; E10c replicates 99.5–99.8% early-fact on a second seed; E11 generalizes across templates, gaps and natural queries but hits a multi-fact binding wall (K=2 47%, K=4/8 ~22–25%).'
  },
  {
    file: 'blog-2026-12-25-engrams-capture-and-a-280m-null.html',
    date: '2026-12-25',
    title: 'Engrams, capture windows, and a 280M-token null',
    summary: 'E2 separation/completion, E3 sparse engram delivery 85.5% vs 12% parents with 2.8× fewer params and 76× fewer added FLOPs/token, E3b detach/freeze trade-off, E4 tag-and-capture 99.98% vs 49.66% single-timescale, and the full 280M 6L/8k plastic pilot: NULL with a loss-weighting confound.'
  },
  {
    file: 'blog-2026-12-24-oracle-memory-neuroscience.html',
    date: '2026-12-24',
    title: 'The oracle test: the backbone can use memory — delivery is the problem',
    summary: 'The 8k from-scratch plastic pilot, the 2-layer minimal-cortex harness, why the learned gates stayed constant, a neuroscience review, and the oracle-memory ceiling: supplied spans are usable at 94.5–95.7%, wrong-book and no-oracle are 0%, so delivery and selectivity are the bottleneck.'
  },
  {
    file: 'blog-2026-12-23-bolt-ons-scale-decision-audit.html',
    date: '2026-12-23',
    title: 'Six more cards, a stricter ruler, and a decision not to scale',
    summary: 'Meta-learning and data/supervision pilots are null, the gated reranker reaches 14/144 open span-exact but fails content specificity, scale/context says DO NOT SCALE, and the benchmark audit keeps v1 clean while flagging one v2 drama book.'
  },
  {
    file: 'blog-2026-12-23-general-semantics.html',
    date: '2026-12-23',
    title: 'Previous data vs the frozen suite: what held up, and what didn\u2019t',
    summary: 'How prototype-era numbers compare with the two frozen general-semantics suites and the five honest-negative mechanism cards that followed.'
  }
];

(() => {
  const posts = Array.isArray(window.BIOBRAIN_BLOGS) ? window.BIOBRAIN_BLOGS : [];
  if (!posts.length) return;
  const here = decodeURIComponent((window.location.pathname.split('/').pop() || ''));
  const idx = posts.findIndex(p => p.file === here);

  function anchor(href, cls, label, title) {
    const a = document.createElement('a');
    a.href = href;
    a.className = cls;
    a.textContent = label;
    if (title) {
      const span = document.createElement('span');
      span.className = 'pager-title';
      span.textContent = title;
      a.appendChild(span);
    }
    return a;
  }

  function fillPager(el, i) {
    el.textContent = '';
    const newer = i > 0 ? posts[i - 1] : null;               // next blog (newer)
    const older = i >= 0 && i < posts.length - 1 ? posts[i + 1] : null; // previous blog (older)

    if (older) {
      el.appendChild(anchor('./' + older.file, 'pager-prev', '\u2190 previous blog', older.title));
    } else {
      const s = document.createElement('span');
      s.className = 'pager-empty';
      s.textContent = 'oldest post';
      el.appendChild(s);
    }

    el.appendChild(anchor('./blogs.html', 'pager-all', 'all blogs'));

    if (newer) {
      el.appendChild(anchor('./' + newer.file, 'pager-next', 'next blog \u2192', newer.title));
    } else {
      const s = document.createElement('span');
      s.className = 'pager-empty pager-next';
      s.textContent = 'latest post';
      el.appendChild(s);
    }
  }

  // Post pages: fill every pager placeholder.
  if (idx >= 0) {
    document.querySelectorAll('.blog-pager, [data-blog-pager]').forEach(el => fillPager(el, idx));
  }

  // Blog index page: render the list from the same array.
  const list = document.getElementById('blogIndexList');
  if (list) {
    list.textContent = '';
    posts.forEach((p, i) => {
      const li = document.createElement('li');
      const meta = document.createElement('div');
      meta.className = 'bi-date';
      meta.textContent = p.date + ' \u00b7 ' + String(i + 1).padStart(2, '0') + ' / ' + String(posts.length).padStart(2, '0');
      const h = document.createElement('h3');
      const a = document.createElement('a');
      a.href = './' + p.file;
      a.textContent = p.title;
      h.appendChild(a);
      const para = document.createElement('p');
      para.textContent = p.summary || '';
      li.appendChild(meta);
      li.appendChild(h);
      if (p.summary) li.appendChild(para);
      list.appendChild(li);
    });
  }
})();
