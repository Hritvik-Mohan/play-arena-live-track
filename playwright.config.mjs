import { defineConfig } from '@playwright/test';
export default defineConfig({
  testDir: 'tests/e2e',
  timeout: 30000,
  use: { baseURL: 'http://localhost:8123', viewport: { width: 1200, height: 900 } },
  webServer: { command: 'python3 -m http.server 8123', port: 8123, reuseExistingServer: true },
});
