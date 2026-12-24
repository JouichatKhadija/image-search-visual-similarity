import { chromium } from 'playwright';
import { execFileSync } from 'node:child_process';
import { existsSync, readdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const project = dirname(fileURLToPath(import.meta.url));
const webm = join(project, 'demo-interface.webm');
const mp4 = join(project, 'demo-interface.mp4');

function findFfmpeg() {
  const candidates = ['ffmpeg'];
  if (process.env.FFMPEG_PATH) candidates.push(process.env.FFMPEG_PATH);

  const packagesRoot = process.env.LOCALAPPDATA
    ? join(process.env.LOCALAPPDATA, 'Microsoft', 'WinGet', 'Packages')
    : null;
  if (packagesRoot && existsSync(packagesRoot)) {
    const packages = readdirSync(packagesRoot, { withFileTypes: true })
      .filter((entry) => entry.isDirectory() && entry.name.toLowerCase().startsWith('gyan.ffmpeg_'));
    for (const packageEntry of packages) {
      const packageRoot = join(packagesRoot, packageEntry.name);
      for (const versionEntry of readdirSync(packageRoot, { withFileTypes: true })) {
        if (!versionEntry.isDirectory()) continue;
        const candidate = join(packageRoot, versionEntry.name, 'bin', 'ffmpeg.exe');
        if (existsSync(candidate)) candidates.push(candidate);
      }
    }
  }

  for (const candidate of candidates) {
    try {
      execFileSync(candidate, ['-version'], { stdio: 'ignore' });
      return candidate;
    } catch (error) {
      if (error.code !== 'ENOENT') throw error;
    }
  }

  throw new Error('FFmpeg is missing. Install it with: winget install Gyan.FFmpeg');
}

const ffmpeg = findFfmpeg();
const browser = await chromium.launch({ headless: false });
const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
let recordingStarted = false;

async function search(chapter, buttonName) {
  if (recordingStarted) await page.screencast.showChapter(chapter);
  await page.getByRole('button', { name: buttonName }).click();
  const [response] = await Promise.all([
    page.waitForResponse(
      (item) => item.url().includes('/api/search') && item.request().method() === 'POST',
      { timeout: 180000 },
    ),
    page.getByRole('button', { name: 'Lancer la recherche' }).click(),
  ]);
  if (!response.ok()) {
    throw new Error(`POST /api/search failed: HTTP ${response.status()} ${await response.text()}`);
  }
  await page.locator('.result-card').first().waitFor({ timeout: 120000 });
  await page.waitForTimeout(1000);
  const count = await page.locator('.result-card').count();
  if (count !== 6) throw new Error(`${chapter} : 6 résultats attendus, ${count} obtenus`);
  await page.locator('.result-card').last().scrollIntoViewIfNeeded();
  await page.waitForTimeout(recordingStarted ? 1000 : 0);
  console.log(`${chapter}: POST ${response.status()}, ${count} résultats.`);
}

try {
  const health = await fetch('http://127.0.0.1:5173/api/status');
  if (!health.ok) throw new Error(`L’API ne répond pas: HTTP ${health.status}`);

  console.log('Prévalidation des deux modes avant la capture…');
  await page.goto('http://127.0.0.1:5173/', { waitUntil: 'networkidle' });
  await page.locator('input[type=file]').setInputFiles(
    join(project, 'data', 'queries', 'accordion', 'image_0002.jpg'),
  );
  await search('Prévalidation couleur', /Couleur/);
  await search('Prévalidation forme', /Forme/);

  await page.goto('http://127.0.0.1:5173/', { waitUntil: 'networkidle' });
  await page.screencast.start({ path: webm, size: { width: 1280, height: 720 } });
  recordingStarted = true;
  if ((await page.evaluate(() => document.visibilityState)) !== 'visible') {
    throw new Error('Le navigateur de démonstration n’est pas visible.');
  }
  await page.screencast.showActions();

  await page.screencast.showChapter('Ouvrir l’interface');
  await page.waitForTimeout(1500);

  await page.screencast.showChapter('Choisir une image');
  await page.locator('input[type=file]').setInputFiles(
    join(project, 'data', 'queries', 'accordion', 'image_0002.jpg'),
  );
  await page.waitForTimeout(1500);

  await search('Recherche par couleur', /Couleur/);
  await search('Recherche par forme', /Forme/);

  await page.waitForTimeout(4000);
} finally {
  try {
    if (recordingStarted) await page.screencast.stop();
  } finally {
    await browser.close();
  }
}

execFileSync(ffmpeg, [
  '-y', '-i', webm,
  '-filter_complex',
  '[0:v]split=2[main][tail];' +
    '[main]trim=start=0:end=124,setpts=(PTS-STARTPTS)/4.8,tpad=stop_mode=clone:stop_duration=4[v0];' +
    '[tail]trim=start=124:end=237,setpts=(PTS-STARTPTS)/4.8,tpad=stop_mode=clone:stop_duration=4[v1];' +
    '[v0][v1]concat=n=2:v=1:a=0,fps=30,format=yuv420p[v]',
  '-map', '[v]',
  '-c:v', 'libx264', '-crf', '20',
  '-movflags', '+faststart',
  mp4,
], { stdio: 'inherit' });

console.log(`Vidéo créée : ${mp4}`);
