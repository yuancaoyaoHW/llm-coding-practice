import { expect, test } from '@playwright/test';
import { spawn } from 'node:child_process';

let server;

test.beforeAll(async () => {
  server = spawn('python3', ['app/server.py', '8130'], { stdio: 'ignore' });
  await waitForServer('http://127.0.0.1:8130/problems');
});

test.afterAll(() => {
  server?.kill();
});

test('problem detail IDE loads solution and runs tests through the Python API', async ({ page }) => {
  await page.goto('/problems/vit-patch', { waitUntil: 'domcontentloaded', timeout: 60000 });
  await expect(page.getByRole('heading', { name: 'ViT Patch Embedding' })).toBeVisible();
  await expect(page.locator('.monaco-editor')).toBeVisible();
  await expect(page.getByRole('button', { name: /题目描述/ })).toBeVisible();
  await expect(page.getByRole('button', { name: /Case 1/ })).toBeVisible();

  await page.getByRole('button', { name: /载入参考代码/ }).click();
  const runRequest = page.waitForRequest((request) => request.method() === 'POST' && request.url().endsWith('/api/run'));
  await page.getByRole('button', { name: /运行测试/ }).click();

  const request = await runRequest;
  expect(request.postDataJSON()).toMatchObject({ slug: 'vit-patch' });
  await expect(page.locator('[data-run-case-status]').first()).toBeVisible({ timeout: 15000 });
});

async function waitForServer(url) {
  const deadline = Date.now() + 10000;
  while (Date.now() < deadline) {
    try {
      const response = await fetch(url);
      if (response.ok) return;
    } catch {
      // retry until server is ready
    }
    await new Promise((resolve) => setTimeout(resolve, 200));
  }
  throw new Error(`server did not start: ${url}`);
}


test('problem detail editor unwraps legacy python draft state', async ({ page }) => {
  await page.request.post('/api/state', {
    data: {
      problemDrafts: {
        rope: JSON.stringify({ python: 'import torch\n\ndef apply_rope(q, k):\n    return q, k' }),
      },
    },
  });
  await page.goto('/problems/rope', { waitUntil: 'domcontentloaded', timeout: 60000 });

  const editor = page.locator('.monaco-editor');
  await expect(editor).toBeVisible();
  await expect(editor).toContainText('import torch');
  await expect(editor).not.toContainText('{"python"');
});

test('desktop problem detail workspace uses the available width', async ({ page }) => {
  await page.setViewportSize({ width: 1920, height: 1080 });
  await page.goto('/problems/rope', { waitUntil: 'domcontentloaded', timeout: 60000 });

  const workspace = page.locator('.problem-workspace');
  await expect(workspace).toBeVisible();

  const box = await workspace.boundingBox();
  expect(box).not.toBeNull();
  expect(box.x).toBeLessThanOrEqual(80);
  expect(box.width).toBeGreaterThanOrEqual(1760);
});

test('mobile workspace tabs show one pane at a time', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/problems/vit-patch', { waitUntil: 'domcontentloaded', timeout: 60000 });

  const problemPane = page.locator('[data-workspace-pane="problem"]');
  const editorPane = page.locator('[data-workspace-pane="editor"]');
  const resultsPane = page.locator('[data-workspace-pane="results"]');

  await expect(page.locator('[data-mobile-workspace-tab]')).toBeVisible();
  await expect(problemPane).toBeVisible();
  await expect(editorPane).toBeHidden();
  await expect(resultsPane).toBeHidden();

  await page.getByRole('button', { name: 'editor' }).click();
  await expect(problemPane).toBeHidden();
  await expect(editorPane).toBeVisible();
  await expect(resultsPane).toBeHidden();

  await page.getByRole('button', { name: 'results' }).click();
  await expect(problemPane).toBeHidden();
  await expect(editorPane).toBeHidden();
  await expect(resultsPane).toBeVisible();
});
