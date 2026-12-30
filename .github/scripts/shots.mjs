// Uses the demo page the way a visitor would, on a desktop and a phone, checks that its search matches the
// Python service, and takes the README's pictures: node shots.mjs <page-url> <out-dir>
import assert from "node:assert/strict";
import { chromium } from "playwright";
import { AxeBuilder } from "@axe-core/playwright";

const [url, out] = process.argv.slice(2);
const browser = await chromium.launch();
for (const [name, viewport] of [["desktop", { width: 1440, height: 900 }], ["phone", { width: 390, height: 844 }]]) {
  const context = await browser.newContext({ viewport });
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  const shot = (n) => name === "desktop" && page.screenshot({ path: `${out}/${n}.png` });
  const ask = async (q) => {
    await page.locator("#q").fill(q);
    await page.keyboard.press("Enter");
    await page.waitForFunction((x) => document.body.dataset.asked === x, q);
    await page.waitForTimeout(600);
  };
  const axe = async (where) => {
    const { violations } = await new AxeBuilder({ page }).analyze();
    assert.deepEqual(violations.map((v) => `${where}: ${v.id} ${v.nodes[0].target}`), []);
    assert.ok((await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)) <= 0, `${where}: no sideways scroll`);
  };

  await page.goto(url, { waitUntil: "networkidle" });
  await page.waitForFunction(() => document.body.dataset.ready === "1", null, { timeout: 30_000 });
  assert.equal(await page.evaluate(() => document.body.dataset.parity), "ok", await page.locator("#parity").innerText());
  assert.ok(await page.locator("#page mark").count(), "opens with the answer marked on its page");
  await page.waitForTimeout(600);
  await axe("opening");
  await shot("answer");

  // Every listed question gets a reply, and an answer always has its lines marked.
  const listed = await page.evaluate(async () => (await fetch("answers.json").then((r) => (r.ok ? r.json() : { answers: [] }))).answers.map((a) => [a.question, a.outcome]));
  for (const [q, outcome] of listed) {
    await ask(q);
    assert.ok(await page.locator("#answer .text").innerText(), q);
    if (outcome === "answered") {
      assert.ok(await page.locator("#page mark").count(), `${q}: lines marked`);
      assert.ok(await page.locator("#answer .cite").count(), `${q}: source named`);
    }
  }
  console.log(`${name}: ${listed.filter(([, o]) => o === "answered").length} of ${listed.length} recorded questions answered`);
  if (listed.length) {
    await page.locator(".did summary").click();
    await axe("steps");
    await shot("steps");
  }

  // A visitor's own words, with none of the handbook's exact ones.
  await ask("what happens if I lose my laptop");
  assert.match(await page.locator("#page mark").allInnerTexts().then((t) => t.join(" ")), /lost or stolen device/);
  await shot("own-words");
  await ask("banana bread recipe");
  assert.match(await page.locator("#answer").innerText(), /doesn't say/);
  await page.locator("#tabs button", { hasText: "Security" }).click();
  assert.match(await page.locator("#page").innerText(), /Security basics/);

  await page.locator("#golden button").first().click();
  await page.waitForTimeout(500);
  await page.locator("#gate").scrollIntoViewIfNeeded();
  await shot("gate");
  await axe("gate");
  assert.deepEqual(errors, []);
  await context.close();
}
await browser.close();
