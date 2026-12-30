// Plays one game on docs/shogi/index.html in a headless browser, by clicking, and takes a picture whenever it is the visitor's turn.
//     NODE_PATH=$(npm root -g) node scripts/shogi_screens.js OUT_FOLDER SEED
// The pictures of the paper are from seed 2: python scripts/shogi_screens.py OUT_FOLDER puts them into paper/figures.
// The visitor is a material search two plies deep that breaks ties at random. SEED fixes all random numbers of the page and the visitor.
const {chromium} = require('playwright'), fs = require('fs'), path = require('path');
const [out, seed] = [process.argv[2], +process.argv[3] || 1];

// runs in the page: the moves so far and the visitor's next one, as {from, to, promote}, squares numbered as in data-s
const think = () => {
  const S = Shogi, moves = JSON.parse(localStorage.getItem('qshogi1')).moves, line = [S.start()];
  for (const t of moves) { const p = line.at(-1); line.push(S.push(p, S.legal(p).find(m => S.text(p, m) === t))); }
  const worth = [0, 1, 5, 6, 8, 10, 0, 6, 6, 11, 13], material = p => {
    let v = 0;
    p.b.forEach(c => { v += (c > 10 ? -1 : 1) * worth[c > 10 ? c - 10 : c]; });
    p.h.forEach((h, i) => h.forEach((n, j) => { v += (i ? -1 : 1) * n * worth[j + 1]; }));
    return v; };
  const search = (p, d) => { if (!d) return material(p); const L = S.legal(p); return L.length ? Math.max(...L.map(m => -search(S.push(p, m), d - 1))) : -1e6; };
  const now = line.at(-1), L = S.legal(now).map(m => [-search(S.push(now, m), 1), Math.random(), m]).sort((a, b) => b[0] - a[0] || b[1] - a[1]);
  return {moves, say: document.getElementById('say').textContent, over: !document.getElementById('ask').hidden, move: L.length ? L[0][2] : null,
    values: [...document.querySelectorAll('#moves button')].map(b => b.textContent)};
};

(async () => {
  const browser = await chromium.launch(), page = await browser.newPage({viewport: {width: 1180, height: 800}, deviceScaleFactor: 2});
  await page.addInitScript(s => { let a = s; Math.random = () => { a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }, seed);
  await page.goto('file://' + path.resolve(__dirname, '../docs/shogi/index.html'));
  await page.click('#new');
  const click = s => page.evaluate(s => document.querySelector(`#board [data-s="${s}"]`).dispatchEvent(new MouseEvent('click', {bubbles: true})), s), log = [];
  for (let k = 0; k < 60; k++) {
    await page.waitForFunction(() => !document.getElementById('ask').hidden || /Your move/.test(document.getElementById('say').textContent), null, {timeout: 30000});
    await page.waitForTimeout(100);
    const s = await page.evaluate(think), n = String(s.moves.length).padStart(2, '0');
    await page.locator('#stage').screenshot({path: `${out}/g${seed}_${n}.png`});
    await page.screenshot({path: `${out}/p${seed}_${n}.png`});
    log.push(s);
    if (s.over) {                                                 // 'Look at the board' puts the card away
      await page.click('#ask button:nth-of-type(3)');
      await page.locator('#stage').screenshot({path: `${out}/g${seed}_end.png`});
      break;
    }
    await click(s.move.from);
    await click(s.move.to);
    if (await page.isVisible('#ask .main') && /Promote/.test(await page.textContent('#ask'))) await page.click(`#ask button:nth-of-type(${s.move.promote ? 1 : 2})`);
  }
  fs.writeFileSync(`${out}/g${seed}.json`, JSON.stringify(log, null, 1));
  console.log(seed, log.at(-1).moves.length, log.at(-1).say, log.at(-1).moves.join(' '));
  await browser.close();
})();
