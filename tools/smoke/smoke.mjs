#!/usr/bin/env node
// Headless-Chrome smoke test for the built site.
//
// It serves a built site folder, opens pages in Chrome, renders every figure
// and reports anything broken:
//   - library figures (.fig) that end in an error state or never finish
//   - legacy widgets (.widget, .viz) that show an error
//   - MathJax TeX errors (<mjx-merror>)
//   - JavaScript errors and failed script loads
//
// Usage (from the repo root, after `python -m mkdocs build -d <dir>`):
//   node tools/smoke/smoke.mjs --site <dir> [--pages nn/mlp,essentials/vectors]
//                              [--dark] [--shots <dir>] [--fullpage] [--jobs 4]
//                              [--width 1280]
// --pages takes page paths relative to the site root (with or without a trailing
// slash); without it, every page is checked. --shots saves one PNG per figure
// (and per page with --fullpage) so you can look at them. --width sets the
// viewport width in px (default 1280); use --width 390 to check phone layouts.
// Exit code 1 if any problem is found.

import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import puppeteer from "puppeteer-core";

const args = process.argv.slice(2);
const opt = (name, dflt) => { const i = args.indexOf("--" + name); return i >= 0 ? (args[i + 1] && !args[i + 1].startsWith("--") ? args[i + 1] : true) : dflt; };
const SITE = path.resolve(opt("site", "site"));
const PAGES = opt("pages", null);
const DARK = !!opt("dark", false);
const SHOTS = opt("shots", null);
const FULLPAGE = !!opt("fullpage", false);
const JOBS = parseInt(opt("jobs", "4"), 10);
const TIMEOUT = parseInt(opt("timeout", "45000"), 10);
const WIDTH = parseInt(opt("width", "1280"), 10);

if (!fs.existsSync(path.join(SITE, "index.html"))) {
  console.error("No built site at " + SITE + " (run: python -m mkdocs build -d <dir>)");
  process.exit(2);
}

/* ---------------------------------------------------------------- server */
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".png": "image/png", ".svg": "image/svg+xml",
  ".json": "application/json", ".xml": "application/xml", ".woff2": "font/woff2", ".ico": "image/x-icon", ".txt": "text/plain" };
const server = http.createServer((req, res) => {
  let p = decodeURIComponent(new URL(req.url, "http://x").pathname);
  if (p.endsWith("/")) p += "index.html";
  const file = path.join(SITE, p);
  if (!file.startsWith(SITE) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) { res.writeHead(404); res.end("not found"); return; }
  res.writeHead(200, { "content-type": TYPES[path.extname(file)] || "application/octet-stream" });
  fs.createReadStream(file).pipe(res);
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const BASE = "http://127.0.0.1:" + server.address().port + "/";

/* ----------------------------------------------------------------- pages */
function allPages(dir, rel = "") {
  let out = [];
  for (const name of fs.readdirSync(dir)) {
    const full = path.join(dir, name), r = rel ? rel + "/" + name : name;
    if (fs.statSync(full).isDirectory()) {
      if (["assets", "javascripts", "stylesheets", "search"].includes(name)) continue;
      out = out.concat(allPages(full, r));
    } else if (name === "index.html") out.push(rel ? rel + "/" : "");
  }
  return out;
}
let pages = PAGES ? String(PAGES).split(",").map((s) => s.trim().replace(/^\/+/, "").replace(/index\.html$/, "")).map((s) => (s && !s.endsWith("/") ? s + "/" : s))
  : allPages(SITE).sort();

/* ---------------------------------------------------------------- chrome */
const CANDIDATES = [process.env.CHROME_PATH,
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser"].filter(Boolean);
const exe = CANDIDATES.find((p) => fs.existsSync(p));
if (!exe) { console.error("Chrome not found; set CHROME_PATH."); process.exit(2); }
const browser = await puppeteer.launch({
  executablePath: exe, headless: true,
  args: ["--no-sandbox", "--enable-unsafe-swiftshader", "--use-angle=swiftshader", "--ignore-gpu-blocklist", "--disable-dev-shm-usage"]
});
if (SHOTS) fs.mkdirSync(SHOTS, { recursive: true });

async function settle(page, label) {
  // Mount every figure, then wait until none is pending/loading.
  await page.evaluate(() => { if (window.Figs) window.Figs.mountAll(); });
  try {
    await page.waitForFunction(() => {
      const figs = [...document.querySelectorAll(".fig[data-fig]")];
      return figs.every((f) => ["ready", "error"].includes(f.getAttribute("data-fig-state")));
    }, { timeout: TIMEOUT, polling: 250 });
  } catch (e) { /* reported below */ }
  // Let MathJax and transitions finish.
  await page.evaluate(() => (window.MathJax && MathJax.startup && MathJax.startup.promise) ? MathJax.startup.promise : null).catch(() => {});
  await new Promise((r) => setTimeout(r, 900));
  return page.evaluate((label) => {
    const issues = [];
    document.querySelectorAll(".fig[data-fig]").forEach((f) => {
      const st = f.getAttribute("data-fig-state"), name = f.getAttribute("data-fig");
      if (st !== "ready") issues.push(label + "figure '" + name + "' is " + st + (f.querySelector(".fig-error") ? ": " + f.querySelector(".fig-error").textContent : ""));
      else if (!f.querySelector(".fig-body *")) issues.push(label + "figure '" + name + "' rendered nothing");
    });
    document.querySelectorAll(".widget").forEach((w) => {
      if (/^(Unknown widget|Widget error)/.test(w.textContent.trim())) issues.push(label + "widget '" + w.dataset.widget + "': " + w.textContent.trim().slice(0, 120));
    });
    document.querySelectorAll(".viz").forEach((v) => {
      if (/this figure failed to load/.test(v.textContent)) issues.push(label + "viz '" + v.dataset.viz + "' failed");
    });
    document.querySelectorAll("mjx-merror").forEach((m) => {
      issues.push(label + "MathJax error: " + (m.getAttribute("data-mjx-error") || m.textContent).slice(0, 160));
    });
    return { issues, figs: [...document.querySelectorAll(".fig[data-fig]")].map((f) => f.getAttribute("data-fig")) };
  }, label);
}

async function check(rel) {
  const page = await browser.newPage();
  await page.setViewport({ width: WIDTH, height: 900, deviceScaleFactor: 1 });
  const errors = [];
  page.on("pageerror", (e) => errors.push("JS error: " + (e.message || e).toString().split("\n")[0]));
  page.on("console", (m) => {
    if (m.type() !== "error") return;
    const txt = m.text();
    // Generic resource failures carry no URL; they're judged by the response handler below.
    if (/favicon|Failed to load resource/.test(txt)) return;
    errors.push("console: " + txt.slice(0, 200));
  });
  page.on("response", (r) => {
    const u = r.url(), type = r.request().resourceType();
    const ours = u.startsWith(BASE) || /cdn\.jsdelivr\.net|unpkg\.com/.test(u);
    if (ours && r.status() >= 400 && ["script", "stylesheet", "document", "image"].includes(type)) errors.push("HTTP " + r.status() + " for " + u);
  });
  page.on("requestfailed", (r) => {
    const u = r.url();
    if (/\.(js|css)(\?|$)/.test(u) && !/googletagmanager|analytics/.test(u)) errors.push("failed to load " + u);
  });
  const url = BASE + rel;
  try {
    await page.goto(url, { waitUntil: "networkidle2", timeout: 60000 });
  } catch (e) { errors.push("navigation: " + e.message); }
  const light = await settle(page, "");
  let issues = light.issues;
  const slug = (rel || "home").replace(/\/$/, "").replace(/\//g, "__");
  async function shoot(suffix) {
    if (!SHOTS) return;
    const figs = await page.$$(".fig[data-fig]");
    for (const f of figs) {
      const name = await f.evaluate((n) => n.getAttribute("data-fig"));
      await f.evaluate((n) => n.scrollIntoView({ block: "center" }));
      await new Promise((r) => setTimeout(r, 150));
      try { await f.screenshot({ path: path.join(SHOTS, slug + "__" + name + suffix + ".png") }); } catch (e) { /* off-screen */ }
    }
    if (FULLPAGE) await page.screenshot({ path: path.join(SHOTS, slug + suffix + ".png"), fullPage: true });
  }
  await shoot("");
  if (DARK) {
    await page.evaluate(() => document.body.setAttribute("data-md-color-scheme", "slate"));
    await new Promise((r) => setTimeout(r, 300));
    const dark = await settle(page, "[dark] ");
    issues = issues.concat(dark.issues);
    await shoot("-dark");
  }
  await page.close();
  return { rel, figs: light.figs, issues: [...new Set(errors.concat(issues))] };
}

let bad = 0, nfigs = 0;
const queue = pages.slice();
async function worker() {
  while (queue.length) {
    const rel = queue.shift();
    const r = await check(rel);
    nfigs += r.figs.length;
    if (r.issues.length) {
      bad++;
      console.log("✗ /" + rel + "  (" + r.figs.length + " figures)");
      r.issues.forEach((i) => console.log("    - " + i));
    } else console.log("✓ /" + rel + (r.figs.length ? "  (" + r.figs.length + " figures)" : ""));
  }
}
await Promise.all(Array.from({ length: Math.max(1, JOBS) }, worker));
await browser.close();
server.close();
console.log("\n" + pages.length + " pages, " + nfigs + " library figures, " + bad + " page(s) with problems.");
process.exit(bad ? 1 : 0);
