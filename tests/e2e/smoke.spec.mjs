// Smoke test on ?demo: the page loads, karts move, the speed profile matches the track, no console errors.
import { test, expect } from '@playwright/test';
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import path from 'node:path';

const root = path.resolve(import.meta.dirname, '..', '..');
const prof = JSON.parse(readFileSync(path.join(root, 'kart_profile', 'speed_profile.json'), 'utf8'));

function watchErrors(page) {
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  return errors;
}

test('demo over HTTP: karts move, profile loaded from JSON and matches the track', async ({ page }) => {
  const errors = watchErrors(page);
  await page.goto('/?demo');
  await expect(page.locator('#kartLayer > g')).toHaveCount(9, { timeout: 15000 });
  const before = await page.locator('#kartLayer > g').first().getAttribute('transform');
  await page.waitForTimeout(1500);
  const after = await page.locator('#kartLayer > g').first().getAttribute('transform');
  expect(after).not.toBe(before);                                   // karts are moving
  const s = await page.evaluate(() => ({ src: activeProfile().source, hash: trackHash(track), p: activeProfile().track?.hash }));
  expect(s.src).toBe(prof.source);
  expect(s.hash).toBe(prof.track.hash);                             // JS hash == Python hash
  await expect(page.locator('#profNote')).toHaveText(/Default profile/);
  await expect(page.locator('#profNote')).not.toHaveText(/different track/);
  expect(errors).toEqual([]);
});

test('Realistic motion switches between profile and constant speed', async ({ page }) => {
  await page.goto('/?demo');
  await expect(page.locator('#kartLayer > g')).toHaveCount(9, { timeout: 15000 });
  const on = await page.evaluate(() => timeToDist(0.5));
  await page.locator('#profOn').uncheck();
  expect(await page.evaluate(() => timeToDist(0.5))).toBe(0.5);
  await page.locator('#profOn').check();
  expect(await page.evaluate(() => timeToDist(0.5))).toBeCloseTo(on, 6);
  expect(on).not.toBe(0.5);
});

test('moving start/finish warns that the profile no longer fits', async ({ page }) => {
  await page.goto('/?demo');
  await page.locator('#sfRange').fill('300');
  await expect(page.locator('#profNote')).toHaveText(/different track/);
  await page.evaluate(() => document.querySelector('#resetTrackBtn').click());
  await expect(page.locator('#profNote')).not.toHaveText(/different track/);
});

test('opened from disk: uses the built-in copy of track and profile', async ({ page }) => {
  const errors = watchErrors(page);
  await page.goto(pathToFileURL(path.join(root, 'index.html')).href + '?demo');
  await expect(page.locator('#kartLayer > g')).toHaveCount(9, { timeout: 15000 });
  const s = await page.evaluate(() => ({ src: activeProfile().source, hash: trackHash(track) }));
  expect(s).toEqual({ src: prof.source, hash: prof.track.hash });
  expect(errors).toEqual([]);
});

test('old Play_Arena_Live_Track.html link redirects to the root, keeping ?demo', async ({ page }) => {
  await page.goto('/Play_Arena_Live_Track.html?demo');
  await page.waitForURL(u => new URL(u).pathname === '/' && new URL(u).search === '?demo');
  await expect(page.locator('#kartLayer > g')).toHaveCount(9, { timeout: 15000 });
});
