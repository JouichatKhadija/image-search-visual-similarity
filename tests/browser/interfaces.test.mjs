/* Browser tests of the React and Streamlit interfaces on the real collection.
 *
 * Run from the project root, after building the React interface:
 *   npm install
 *   node --test tests/browser/interfaces.test.mjs
 *
 * The test starts and stops its own servers. It uses Microsoft Edge by
 * default; set BROWSER_CHANNEL=chrome to use Google Chrome.
 */
import assert from 'node:assert/strict';
import { execFileSync, spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { after, before, describe, test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const root = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
const windows = process.platform === 'win32';
const python = join(root, '.venv', windows ? 'Scripts/python.exe' : 'bin/python');
const REACT = 'http://127.0.0.1:8010';
const STREAMLIT = 'http://127.0.0.1:8511';
const ready = existsSync(join(root, 'data/queries/sunflower')) && existsSync(join(root, 'web/dist/index.html'));

const servers = [];
let browser;
let files;

const query = (category) => {
  const folder = join(root, 'data/queries', category);
  return join(folder, readdirSync(folder).sort()[0]);
};
const digest = (bytes) => createHash('sha256').update(bytes).digest('hex');
const score = (value) => value.toFixed(4);

function start(args) {
  servers.push(spawn(python, ['-m', ...args], { cwd: root, stdio: 'ignore', env: { ...process.env, IMAGE_SEARCH_ENABLE_EXTENSIONS: '' } }));
}

async function until(url, accept) {
  for (let attempt = 0; attempt < 120; attempt += 1) {
    try {
      if (accept(await (await fetch(url)).text())) return;
    } catch {
      /* The server is still starting. */
    }
    await new Promise((resolve) => setTimeout(resolve, 500));
  }
  throw new Error(`No answer from ${url}`);
}

/* Every page also checks that nothing failed silently. */
async function open(url, viewport = { width: 1440, height: 900 }) {
  const page = await browser.newPage({ viewport });
  page.problems = [];
  page.on('pageerror', (error) => page.problems.push(String(error)));
  page.on('console', (message) => message.type() === 'error' && page.problems.push(message.text()));
  page.on('response', (response) => response.status() >= 400 && page.problems.push(`${response.status()} ${response.url()}`));
  await page.goto(url, { waitUntil: 'networkidle' });
  return page;
}

async function apiRanking(path, form) {
  const body = new FormData();
  body.append('image', new Blob([readFileSync(path)]), 'query.jpg');
  for (const [key, value] of Object.entries(form)) body.append(key, value);
  const data = await (await fetch(`${REACT}/api/search`, { method: 'POST', body })).json();
  return data.results.map((item) => [`${item.rank}`, item.filename, score(item.score)]);
}

before(async () => {
  if (!ready) return;
  files = mkdtempSync(join(tmpdir(), 'image-search-'));
  writeFileSync(join(files, 'text.txt'), 'not an image');
  writeFileSync(join(files, 'corrupt.jpg'), 'not an image');
  execFileSync(python, ['-c', 'import cv2,numpy,sys; cv2.imwrite(sys.argv[1], numpy.full((120,160,3),128,numpy.uint8))', join(files, 'uniform.png')]);
  start(['uvicorn', 'api_server:app', '--app-dir', 'src', '--host', '127.0.0.1', '--port', '8010', '--log-level', 'warning']);
  start(['streamlit', 'run', 'src/image_search/app.py', '--server.headless', 'true', '--server.port', '8511']);
  browser = await chromium.launch({ channel: process.env.BROWSER_CHANNEL || 'msedge' });
  await Promise.all([
    until(`${REACT}/api/status`, (text) => text.includes('"ready"')),
    until(`${STREAMLIT}/_stcore/health`, (text) => text.includes('ok')),
  ]);
});

after(async () => {
  await browser?.close();
  for (const server of servers) {
    if (windows) execFileSync('taskkill', ['/PID', `${server.pid}`, '/T', '/F'], { stdio: 'ignore' });
    else server.kill();
  }
  if (files) rmSync(files, { recursive: true, force: true });
});

describe('React', { skip: !ready, concurrency: 3 }, () => {
  const upload = (page, path) => page.locator('input[type=file]').setInputFiles(path);
  const launch = async (page, searches = 1) => {
    const answers = [];
    const collect = (response) => response.url().endsWith('/api/search') && answers.push(response);
    page.on('response', collect);
    await page.getByRole('button', { name: 'Search', exact: true }).click();
    await page.locator('.group h2').nth(searches - 1).waitFor();
    page.off('response', collect);
    return Promise.all(answers.map(async (answer) => ({ sent: answer.request().postData() || '', data: await answer.json() })));
  };
  const cards = (page, group = '.group') => page.locator(`${group} .result-card`).evaluateAll((items) =>
    items.map((item) => [
      item.querySelector('.rank').textContent,
      item.querySelector('.card-name small').textContent,
      item.querySelector('.card-score b').textContent,
    ]));
  const received = (data) => data.results.map((item) => [`${item.rank}`, item.filename, score(item.score)]);

  test('home shows the collection, the settings and the examples', async () => {
    const page = await open(REACT);
    assert.match(await page.locator('.topbar').innerText(), /8,634 images in 102 categories/);
    assert.equal(await page.locator('.mode-button').count(), 3);
    assert.equal(await page.locator('.samples button').count(), 12);
    assert.equal(await page.locator('.evaluation tbody tr').count(), 6);
    assert.deepEqual(page.problems, []);
    await page.close();
  });

  for (const [name, category, mode, descriptor, form] of [
    ['color', 'sunflower', /^Color/, null, { mode: 'color' }],
    ['Fourier shape', 'starfish', /^Shape/, 'Fourier', { mode: 'shape', shape_descriptor: 'fourier' }],
    ['Hu shape', 'starfish', /^Shape/, 'Hu moments', { mode: 'shape', shape_descriptor: 'hu' }],
  ]) {
    test(`${name} search displays exactly what the backend returns`, async () => {
      const page = await open(REACT);
      await upload(page, query(category));
      await page.locator('.has-image img').waitFor();
      await page.getByRole('button', { name: mode }).click();
      if (descriptor) await page.locator('.segmented label', { hasText: descriptor }).click();
      const [{ sent, data }] = await launch(page);
      if (sent) for (const value of Object.values(form)) assert.ok(sent.includes(value));
      assert.equal(data.mode, form.mode);
      if (descriptor) assert.equal(data.shape_descriptor, form.shape_descriptor);
      assert.deepEqual(await cards(page), received(data));
      assert.deepEqual(await cards(page), await apiRanking(query(category), { ...form, top_k: '6' }));
      const scores = data.results.map((item) => item.score);
      assert.deepEqual(scores, [...scores].sort((a, b) => a - b));

      await page.waitForLoadState('networkidle');
      const photos = await page.locator('.result-card img').evaluateAll((images) => images.map((image) => ({
        url: image.src,
        loaded: image.naturalWidth > 0,
        style: ['objectFit', 'filter', 'opacity', 'mixBlendMode'].map((key) => getComputedStyle(image)[key]).join(),
      })));
      for (const [index, photo] of photos.entries()) {
        assert.ok(photo.loaded);
        assert.equal(photo.style, 'scale-down,none,1,normal');
        const shown = Buffer.from(await (await fetch(photo.url)).arrayBuffer());
        assert.equal(digest(shown), digest(readFileSync(join(root, 'data/reference', data.results[index].image_id))));
      }
      assert.deepEqual(page.problems, []);
      await page.close();
    });
  }

  test('comparison shows both rankings and the number of shared images', async () => {
    const page = await open(REACT);
    await upload(page, query('sunflower'));
    await page.getByRole('button', { name: /^Compare/ }).click();
    const [color, shape] = await launch(page, 2);
    assert.deepEqual([color.data.mode, shape.data.mode], ['color', 'shape']);
    assert.deepEqual(await cards(page, '.group-color'), received(color.data));
    assert.deepEqual(await cards(page, '.group-shape'), received(shape.data));
    const ids = new Set(color.data.results.map((item) => item.image_id));
    const shared = shape.data.results.filter((item) => ids.has(item.image_id)).length;
    assert.match(await page.locator('.shared').innerText(), shared ? new RegExp(`^${shared} image`) : /^No image in common/);
    await page.close();
  });

  test('K changes the number of results', async () => {
    const page = await open(REACT);
    await upload(page, query('pizza'));
    for (const k of ['1', '12', '30']) {
      await page.locator('#k').fill(k);
      await launch(page);
      assert.equal((await cards(page)).length, Number(k));
    }
    await page.close();
  });

  test('contours are shown apart, and traced on request only', async () => {
    const page = await open(REACT);
    await upload(page, query('starfish'));
    await page.getByRole('button', { name: /^Shape/ }).click();
    await launch(page);
    assert.equal(await page.locator('.result-card svg.silhouette').count(), 6);
    assert.equal(await page.locator('.trace').count(), 0);
    await page.locator('.switch').click();
    assert.equal(await page.locator('.result-card .trace').count(), 6);
    await page.locator('.switch').click();
    assert.equal(await page.locator('.trace').count(), 0);
    await page.locator('.result-card').first().click();
    assert.equal(await page.locator('dialog[open] svg.silhouette').count(), 2);
    await page.getByRole('button', { name: 'Close' }).click();
    assert.equal(await page.locator('dialog[open]').count(), 0);
    await page.close();
  });

  test('missing, unsupported, corrupt and contourless images are explained', async () => {
    const page = await open(REACT);
    const notice = page.locator('.notice').first();
    await page.getByRole('button', { name: 'Search', exact: true }).click();
    assert.match(await notice.innerText(), /Select a query image/);
    await upload(page, join(files, 'text.txt'));
    await page.getByText('Please choose a JPG').waitFor();
    await upload(page, join(files, 'corrupt.jpg'));
    await page.getByText('This image cannot be read').waitFor();
    await upload(page, join(files, 'uniform.png'));
    await page.getByRole('button', { name: /^Shape/ }).click();
    await launch(page);
    assert.match(await notice.innerText(), /No reliable contour/);
    await page.getByRole('button', { name: /^Color/ }).click();
    await launch(page);
    assert.equal((await cards(page)).length, 6);
    await page.close();
  });

  test('phone, tablet and desktop widths never scroll sideways', async () => {
    for (const width of [360, 390, 768, 1024, 1920]) {
      const page = await open(REACT, { width, height: 900 });
      const overflow = () => page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
      assert.ok((await overflow()) <= 0, `home at ${width}`);
      await upload(page, query('sunflower'));
      await page.getByRole('button', { name: /^Compare/ }).click();
      await launch(page, 2);
      assert.ok((await overflow()) <= 0, `results at ${width}`);
      await page.close();
    }
  });
});

describe('Streamlit', { skip: !ready, concurrency: 2 }, () => {
  const idle = async (page) => {
    await page.waitForTimeout(500);
    await page.waitForFunction(() => !document.querySelector('[data-testid="stSpinner"], [data-testid="stStatusWidget"]'));
    await page.waitForTimeout(400);
  };
  const visit = async () => {
    const page = await open(STREAMLIT);
    await page.getByRole('button', { name: 'sunflower' }).waitFor({ timeout: 40000 });
    await idle(page);
    return page;
  };
  const upload = async (page, path) => {
    await page.locator('input[type=file]').setInputFiles(path);
    await idle(page);
  };
  const choose = async (page, label) => {
    const option = page.locator('[data-testid="stRadioOption"]', { hasText: label });
    await option.click();
    await idle(page);
    assert.ok(await option.locator('input').isChecked());
  };
  const launch = async (page) => {
    await page.getByRole('button', { name: 'Search', exact: true }).click();
    await page.locator('.result-line, [data-testid="stAlert"]').first().waitFor({ timeout: 40000 });
    await idle(page);
  };
  const lines = (page) => page.locator('.result-line').evaluateAll((items) => items.map((item) => {
    const [, rank, filename] = item.querySelector('span').textContent.match(/^(\d+)\. (.*)$/);
    return [rank, filename, item.querySelector('b').textContent];
  }));

  for (const [name, category, mode, descriptor, form] of [
    ['color', 'sunflower', /^Color/, null, { mode: 'color' }],
    ['Fourier shape', 'starfish', /^Shape/, null, { mode: 'shape', shape_descriptor: 'fourier' }],
    ['Hu shape', 'starfish', /^Shape/, 'Hu moments', { mode: 'shape', shape_descriptor: 'hu' }],
  ]) {
    test(`${name} search displays the same ranking as the API`, async () => {
      const page = await visit();
      await upload(page, query(category));
      await choose(page, mode);
      if (descriptor) {
        await page.getByRole('combobox', { name: 'Shape descriptor' }).click();
        await page.getByRole('option', { name: descriptor }).click();
        await idle(page);
      }
      await launch(page);
      assert.deepEqual(await lines(page), await apiRanking(query(category), { ...form, top_k: '6' }));
      assert.equal(await page.locator('[class*="st-key-card-"] svg.silhouette').count(), form.mode === 'shape' ? 6 : 0);
      assert.deepEqual(page.problems, []);
      await page.close();
    });
  }

  test('photos are the original files', async () => {
    const page = await visit();
    const source = await page.locator('.st-key-tile-pizza img').getAttribute('src');
    const shown = Buffer.from(await (await fetch(new URL(source, STREAMLIT))).arrayBuffer());
    assert.equal(digest(shown), digest(readFileSync(query('pizza'))));
    await page.close();
  });

  test('comparison displays the two methods', async () => {
    const page = await visit();
    await page.getByRole('button', { name: 'sunflower' }).click();
    await idle(page);
    await choose(page, /^Compare both/);
    await launch(page);
    assert.equal((await lines(page)).length, 12);
    assert.equal(await page.locator('.shared').count(), 1);
    await page.close();
  });

  test('corrupt, contourless and missing inputs are explained', async () => {
    const page = await visit();
    const alert = page.locator('[data-testid="stAlert"]').first();
    await page.getByRole('button', { name: 'Search', exact: true }).click();
    await alert.waitFor();
    assert.match(await alert.innerText(), /Select a query image/);
    await upload(page, join(files, 'corrupt.jpg'));
    assert.match(await alert.innerText(), /cannot be read/);
    await page.close();

    const other = await visit();
    await upload(other, join(files, 'uniform.png'));
    await choose(other, /^Shape/);
    await launch(other);
    assert.match(await other.locator('[data-testid="stAlert"]').first().innerText(), /No reliable contour/);
    await other.close();
  });
});
