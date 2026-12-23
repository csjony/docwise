// Opens the demo page, checks the browser search matches the Python retriever,
// and takes the README screenshots.
// Usage: node shots.mjs <page-url> <out-dir>
import { chromium } from "playwright";

const [url, out] = process.argv.slice(2);
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1360, height: 900 }, colorScheme: "dark", deviceScaleFactor: 2 });
const errors = [];
page.on("pageerror", (e) => errors.push(`page error: ${e.message}`));
await page.goto(url, { waitUntil: "networkidle" });
await page.waitForFunction(() => document.body.dataset.ready === "1", null, { timeout: 30_000 });
if ((await page.evaluate(() => document.body.dataset.parity)) !== "ok") errors.push(`parity: ${await page.locator("#parity").textContent()}`);

await page.locator("#q").fill("How much home internet is reimbursed?");
await page.waitForTimeout(500);
await page.evaluate(() => { document.getElementById("search").scrollIntoView({ block: "start" }); window.scrollBy(0, -16); });
await page.screenshot({ path: `${out}/search.png` });

await page.locator("details summary").first().click();
await page.waitForTimeout(200);
await page.screenshot({ path: `${out}/prompt.png` });

await page.evaluate(() => { document.getElementById("gate").scrollIntoView({ block: "start" }); window.scrollBy(0, -16); });
await page.waitForTimeout(200);
await page.screenshot({ path: `${out}/gate.png` });

await browser.close();
if (errors.length) {
  console.error(errors.join("\n"));
  process.exit(1);
}
