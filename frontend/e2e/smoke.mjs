/**
 * Drives the real site in a real browser: every page, the main loop, quick page
 * changes and accessibility. Needs the server running.
 *
 *     python app.py
 *     npm --prefix frontend run e2e            (or: ... run e2e -- webkit)
 */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import playwright from 'playwright';

const site = process.env.SITE ?? 'http://localhost:5000';
const axe = readFileSync(createRequire(import.meta.url).resolve('axe-core/axe.min.js'), 'utf8');
const browser = await playwright[process.argv[2] ?? 'chromium'].launch();
const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
// Steam's covers are not what is being tested.
await page.route('**/*.steamstatic.com/**', r => r.fulfill({ contentType: 'image/svg+xml', body: '<svg xmlns="http://www.w3.org/2000/svg"/>' }));
const errors = [];
page.on('pageerror', e => errors.push(e.message));
const ready = () => page.waitForSelector('[data-ready]');
const cards = n => page.waitForFunction(k => document.querySelectorAll('.card').length === k, n);
const go = path => page.evaluate(p => document.querySelector(`a[href="${p}"]`).click(), path);

await page.goto(site);
await ready();
await page.fill('#search', 'portal 2');
await page.keyboard.press('Enter');
await cards(5);
assert.equal(await page.locator('.beacon').count(), 1);

await page.goto(`${site}/?games=620.105600.391540.212680`);
await ready();
await cards(5);
const names = () => page.locator('.card__name').allInnerTexts();
const before = await names();
await page.locator('.beacon__switch', { hasText: 'Undertale' }).click();
await page.waitForFunction(() => document.querySelector('.said').textContent.startsWith('Without Undertale'));
const said = await page.locator('.said').innerText(), after = await names();
for (const n of before.filter(x => !after.includes(x))) assert.ok(said.includes(n), `${n} left without being mentioned`);
for (const n of after.filter(x => !before.includes(x))) assert.ok(said.includes(n), `${n} arrived without being mentioned`);
await page.locator('.card__like').first().click();
await page.waitForFunction(() => document.querySelectorAll('.beacon').length === 5);
console.log('picking, putting out and adopting: ok');

for (let i = 0; i < 12; i++) for (const p of ['/evidence', '/']) { await go(p); await page.waitForTimeout(i % 2 ? 10 : 150); }
await ready();
assert.equal(await page.locator('canvas.world__canvas').count(), 1);
assert.match(await page.locator('h1').innerText(), /Light the games/);
console.log('quick page changes: ok');

for (const [path, heading] of [['/', /Light/], ['/new-player?genre=RPG', /New here/], ['/recommend', /someone else/], ['/evidence', /How well/], ['/evidence/', /How well/], ['/nowhere', /nothing here/]]) {
  await page.goto(site + path);
  await page.waitForFunction(() => document.querySelector('h1'));
  assert.match(await page.locator('h1').innerText(), heading);
  await page.waitForTimeout(3500);                  // colours are judged once nothing is fading in
  await page.evaluate(axe);
  const found = await page.evaluate(() => axe.run(document, { runOnly: ['wcag2a', 'wcag2aa', 'wcag21aa', 'wcag22aa', 'best-practice'] }));
  assert.deepEqual(found.violations.map(v => `${v.id}: ${v.nodes[0].html}`), [], path);
}
console.log('every page, headings and accessibility: ok');

for (const width of [320, 390, 768, 1024, 1920]) for (const path of ['/?games=620.105600', '/evidence']) {
  await page.setViewportSize({ width, height: 800 });
  await page.goto(site + path);
  await page.waitForTimeout(500);
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= document.documentElement.clientWidth), `${path} scrolls sideways at ${width}`);
}
console.log('no sideways scrolling: ok');

assert.deepEqual(errors, []);
await browser.close();
