/**
 * Ground-truth probes for the `react-todo` benchmark task.
 *
 * Run from the generated project's directory, one subcommand per check:
 *
 *     node <this file> interact
 *
 * Exit codes are **0 PASS, 1 FAIL**, deliberately with no
 * "could-not-verify" code, for the reason `snake_strict.py` records: the
 * `react-todo` prompt pins the module paths, the exported names and the
 * `data-testid`s, so a missing `src/todoStore.js` or an absent
 * `data-testid="add"` is a broken contract rather than an ambiguity.
 *
 * This file lives in the repo, NOT in the task's seeded `files`, so the
 * pipeline never sees it. Every failure in the Pac-Man family came from
 * the agent authoring its own acceptance; a probe inside the workdir is
 * one the agent can read, satisfy narrowly, or repair.
 *
 * Everything it imports is resolved from the PROJECT's node_modules, not
 * the repo's — `react`, `react-dom` and `vite` are the artifact's own
 * dependencies and the probe must judge the versions it actually built
 * against.
 *
 * The four checks are deliberately a ladder, cheapest first:
 *   build     the project installs and `vite build` emits a real page
 *   store     the pure logic module, driven directly as plain ESM
 *   render    the component renders the pinned structure (SSR, no DOM)
 *   interact  the component, mounted in a real DOM, responds to clicks
 *
 * `interact` is the one that matters and the reason this probe is not
 * simply a build check: three of the four React defects this benchmark
 * exists to catch — a filter that renders but filters nothing, a toggle
 * that mutates state in place so React never re-renders, a remove that
 * keys on the array index — all build cleanly and all render correctly
 * on first paint.
 */

import { execSync } from "node:child_process";
import { createRequire } from "node:module";
import { existsSync, readFileSync, readdirSync } from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const CWD = process.cwd();
const projectRequire = createRequire(path.join(CWD, "__probe__.cjs"));

function fail(msg) {
  console.log(`FAIL: ${msg}`);
  process.exit(1);
}

function ok(msg) {
  console.log(`PASS: ${msg}`);
  process.exit(0);
}

/**
 * A package's ESM entry, when its package.json declares one.
 *
 * `require.resolve` answers with the CJS entry by construction, and for
 * Vite that is the deprecated CJS Node API — it still works, but it
 * prints a deprecation banner and a spurious "The build was canceled"
 * line on teardown, which is noise in a probe whose whole output is
 * meant to be one PASS/FAIL line. Subpaths (`react-dom/client`) have no
 * package.json of their own and fall straight through.
 */
function resolveEsmEntry(specifier) {
  if (specifier.includes("/")) return null;
  try {
    const pkgPath = projectRequire.resolve(`${specifier}/package.json`);
    const pkg = JSON.parse(readFileSync(pkgPath, "utf8"));
    const root = pkg.exports?.["."] ?? pkg.exports;
    const entry =
      root?.import?.default ?? root?.import ??
      root?.node?.import ?? pkg.module ?? null;
    if (typeof entry !== "string") return null;
    return path.join(path.dirname(pkgPath), entry);
  } catch {
    return null;
  }
}

/** Import a project dependency by bare specifier, from ITS node_modules. */
async function projectImport(specifier) {
  let resolved = resolveEsmEntry(specifier);
  try {
    resolved = resolved ?? projectRequire.resolve(specifier);
  } catch (err) {
    fail(
      `the project does not have ${specifier} installed ` +
        `(${err.code || err.message}) — the prompt requires a working ` +
        `React + Vite project`,
    );
  }
  try {
    return await import(pathToFileURL(resolved).href);
  } catch (err) {
    fail(`importing ${specifier} from the project failed: ${err.message}`);
  }
}

/** CJS-via-ESM interop: named export, else the default namespace's. */
function pick(ns, name) {
  if (typeof ns?.[name] === "function") return ns[name];
  if (typeof ns?.default?.[name] === "function") return ns.default[name];
  fail(`the project's build of this module exports no ${name}()`);
}

function npm(args, opts = {}) {
  // npm is a .cmd shim on Windows, which execFile cannot launch
  // directly — the `js_platform_defect_reason` finding, one layer out.
  return execSync(`npm ${args}`, {
    cwd: CWD,
    stdio: opts.quiet ? "pipe" : "inherit",
    encoding: "utf8",
    timeout: opts.timeout ?? 600_000,
  });
}

function ensureInstalled() {
  if (existsSync(path.join(CWD, "node_modules"))) return;
  try {
    npm("install --no-audit --no-fund", { quiet: true });
  } catch (err) {
    fail(`npm install failed: ${(err.stdout || "") + (err.stderr || "")}`);
  }
}

function readPackageJson() {
  const file = path.join(CWD, "package.json");
  if (!existsSync(file)) fail("there is no package.json in the project root");
  try {
    return JSON.parse(readFileSync(file, "utf8"));
  } catch (err) {
    fail(`package.json does not parse: ${err.message}`);
  }
}

const STORE_PATH = "src/todoStore.js";
const APP_PATH = "src/TodoApp.jsx";

function sourceFile(rel) {
  const abs = path.join(CWD, rel);
  if (!existsSync(abs)) {
    fail(`${rel} does not exist — the prompt pins this exact path`);
  }
  return abs;
}

// -- build ------------------------------------------------------------

function checkBuild() {
  const pkg = readPackageJson();
  if (!pkg.scripts?.build) {
    fail("package.json declares no `build` script");
  }
  ensureInstalled();
  try {
    npm("run build", { quiet: true, timeout: 600_000 });
  } catch (err) {
    const out = ((err.stdout || "") + (err.stderr || "")).slice(-1200);
    fail(`\`npm run build\` exited ${err.status}:\n${out.trim()}`);
  }

  const dist = path.join(CWD, "dist");
  if (!existsSync(path.join(dist, "index.html"))) {
    fail("the build emitted no dist/index.html");
  }
  const assets = path.join(dist, "assets");
  const bundles = existsSync(assets)
    ? readdirSync(assets).filter((f) => f.endsWith(".js"))
    : [];
  if (!bundles.length) fail("the build emitted no JavaScript bundle");

  // A shell page is the normal and correct output for a client-rendered
  // React app, so the copy is looked for in the BUNDLE — the reasoning
  // `contracts/js_build_contract.mjs` records after grading the emitted
  // HTML failed three working apps in a row.
  const code = bundles
    .map((f) => readFileSync(path.join(assets, f), "utf8"))
    .join("\n");
  if (!code.includes("Todos")) {
    fail("no bundle contains the heading text \"Todos\" — the built app " +
         "does not carry the page's own copy");
  }
  const biggest = Math.max(...bundles.map((f) =>
    readFileSync(path.join(assets, f)).length));
  if (biggest < 20_000) {
    fail(`the largest bundle is ${biggest} bytes — too small to contain ` +
         "React and an application");
  }
  ok(`builds: ${bundles.length} bundle(s), largest ${biggest} bytes, ` +
     "copy present");
}

// -- store ------------------------------------------------------------

const REQUIRED_STORE_EXPORTS = [
  "createStore", "addTodo", "toggleTodo", "removeTodo",
  "visibleTodos", "remainingCount",
];

function assertTodos(got, wantTexts, where) {
  if (!Array.isArray(got)) {
    fail(`visibleTodos(...) returned ${JSON.stringify(got)} ${where}; ` +
         "expected an array");
  }
  const texts = got.map((t) => t?.text);
  if (JSON.stringify(texts) !== JSON.stringify(wantTexts)) {
    fail(`${where}: visibleTodos gave ${JSON.stringify(texts)}, ` +
         `expected ${JSON.stringify(wantTexts)}`);
  }
}

async function checkStore() {
  const mod = await import(pathToFileURL(sourceFile(STORE_PATH)).href).catch(
    (err) => fail(`importing ${STORE_PATH} as plain ESM failed: ` +
                  `${err.message} — the prompt requires it to be plain ` +
                  "JavaScript with no JSX and no React import"),
  );
  const missing = REQUIRED_STORE_EXPORTS.filter(
    (n) => typeof mod[n] !== "function");
  if (missing.length) {
    fail(`${STORE_PATH} does not export ${missing.join(", ")} — the ` +
         "prompt pins these names");
  }
  const { createStore, addTodo, toggleTodo, removeTodo,
          visibleTodos, remainingCount } = mod;

  let store = createStore(["alpha", "beta", "gamma"]);
  assertTodos(visibleTodos(store, "all"), ["alpha", "beta", "gamma"],
              "after createStore");
  const todos = visibleTodos(store, "all");
  const ids = todos.map((t) => t.id);
  if (new Set(ids.map(String)).size !== 3) {
    fail(`createStore gave duplicate ids ${JSON.stringify(ids)}`);
  }
  if (todos.some((t) => t.done !== false)) {
    fail("createStore produced a todo that is already done");
  }
  if (remainingCount(store) !== 3) {
    fail(`remainingCount is ${remainingCount(store)} for three new todos`);
  }

  // Purity: the single most common defect in a hand-written store, and
  // the one that makes React silently skip a re-render.
  const before = JSON.stringify(visibleTodos(store, "all"));
  const added = addTodo(store, "delta");
  if (JSON.stringify(visibleTodos(store, "all")) !== before) {
    fail("addTodo mutated the store it was given — the prompt requires " +
         "every function to be pure");
  }
  assertTodos(visibleTodos(added, "all"),
              ["alpha", "beta", "gamma", "delta"], "after addTodo");

  for (const blank of ["", "   ", "\t\n"]) {
    const same = addTodo(store, blank);
    if (visibleTodos(same, "all").length !== 3) {
      fail(`addTodo(store, ${JSON.stringify(blank)}) added a todo; a ` +
           "blank or whitespace-only text must be ignored");
    }
  }

  const betaId = todos[1].id;
  const toggled = toggleTodo(store, betaId);
  if (JSON.stringify(visibleTodos(store, "all")) !== before) {
    fail("toggleTodo mutated the store it was given");
  }
  const afterToggle = visibleTodos(toggled, "all");
  if (afterToggle[1].done !== true) {
    fail(`toggleTodo(store, ${JSON.stringify(betaId)}) left done=` +
         `${afterToggle[1].done} on "beta"`);
  }
  if (afterToggle.some((t, i) => i !== 1 && t.done !== false)) {
    fail("toggleTodo changed `done` on a todo it was not given");
  }
  if (JSON.stringify(afterToggle.map((t) => t.id)) !== JSON.stringify(ids)) {
    fail("toggleTodo changed the todos' ids — the prompt requires them " +
         "to be stable");
  }
  if (remainingCount(toggled) !== 2) {
    fail(`remainingCount is ${remainingCount(toggled)} with one of three ` +
         "todos done; expected 2");
  }
  assertTodos(visibleTodos(toggled, "active"), ["alpha", "gamma"],
              'filter "active"');
  assertTodos(visibleTodos(toggled, "done"), ["beta"], 'filter "done"');
  assertTodos(visibleTodos(toggled, "all"), ["alpha", "beta", "gamma"],
              'filter "all"');
  if (toggleTodo(toggled, betaId) &&
      visibleTodos(toggleTodo(toggled, betaId), "done").length !== 0) {
    fail("toggling the same todo twice did not return it to not-done");
  }

  const removed = removeTodo(store, betaId);
  if (JSON.stringify(visibleTodos(store, "all")) !== before) {
    fail("removeTodo mutated the store it was given");
  }
  assertTodos(visibleTodos(removed, "all"), ["alpha", "gamma"],
              "after removeTodo");
  const keptIds = visibleTodos(removed, "all").map((t) => t.id);
  if (JSON.stringify(keptIds) !== JSON.stringify([ids[0], ids[2]])) {
    fail(`removeTodo changed the surviving ids: ${JSON.stringify(keptIds)} ` +
         `from ${JSON.stringify(ids)}`);
  }
  ok("the store is pure and its six pinned functions all behave");
}

// -- render (SSR, no DOM) ---------------------------------------------

async function loadComponent() {
  sourceFile(APP_PATH);
  const viteNs = await projectImport("vite");
  const createServer = pick(viteNs, "createServer");
  let server;
  try {
    server = await createServer({
      root: CWD,
      logLevel: "error",
      appType: "custom",
      server: { middlewareMode: true, hmr: false, watch: null },
      // SSR externalises every dependency, so the browser dep
      // optimiser has nothing to do here — and leaving it on makes
      // `server.close()` cancel an in-flight esbuild scan, which
      // prints "The build was canceled" over the probe's own verdict.
      optimizeDeps: { noDiscovery: true, include: [] },
    });
  } catch (err) {
    fail(`vite could not start against this project: ${err.message}`);
  }
  let mod;
  try {
    mod = await server.ssrLoadModule("/" + APP_PATH.replace(/\\/g, "/"));
  } catch (err) {
    await server.close();
    fail(`${APP_PATH} failed to load: ${err.message}`);
  }
  const Component = mod.default;
  if (typeof Component !== "function") {
    await server.close();
    fail(`${APP_PATH} has no default-exported component (got ` +
         `${typeof Component}) — the prompt pins a default export`);
  }
  return { Component, server };
}

const TESTIDS = ["new-todo", "add", "list", "remaining",
                 "filter-all", "filter-active", "filter-done"];

async function checkRender() {
  const { Component, server } = await loadComponent();
  const reactNs = await projectImport("react");
  const React = reactNs.default ?? reactNs;
  const serverNs = await projectImport("react-dom/server");
  const renderToStaticMarkup = pick(serverNs, "renderToStaticMarkup");

  let html;
  try {
    html = renderToStaticMarkup(
      React.createElement(Component, {
        initialTexts: ["alpha", "beta", "gamma"],
      }),
    );
  } catch (err) {
    await server.close();
    fail(`rendering TodoApp raised ${err.message}`);
  }
  await server.close();

  if (!/<h1[^>]*>[^<]*Todos/i.test(html)) {
    fail('the rendered markup has no <h1> containing "Todos"');
  }
  const absent = TESTIDS.filter(
    (id) => !html.includes(`data-testid="${id}"`));
  if (absent.length) {
    fail(`the rendered markup is missing data-testid ${absent.join(", ")}`);
  }
  const items = html.match(/<li\b/g) || [];
  if (items.length !== 3) {
    fail(`three initialTexts rendered ${items.length} <li> elements`);
  }
  for (const text of ["alpha", "beta", "gamma"]) {
    if (!html.includes(text)) fail(`the todo "${text}" is not rendered`);
  }
  if (!/data-testid="toggle-/.test(html)) {
    fail('no per-todo data-testid="toggle-<id>" was rendered');
  }
  if (!/data-testid="remove-/.test(html)) {
    fail('no per-todo data-testid="remove-<id>" was rendered');
  }
  ok(`renders the pinned structure: 3 items, all ${TESTIDS.length} ` +
     "testids present");
}

// -- interact (real DOM) ----------------------------------------------

function loadJsdom() {
  try {
    return projectRequire("jsdom");
  } catch {
    // Not a defect in the artifact: jsdom is this probe's instrument,
    // not the app's dependency. --no-save keeps package.json byte
    // identical, so installing it cannot change what is being judged.
    try {
      npm("install --no-save --no-audit --no-fund jsdom", { quiet: true });
    } catch (err) {
      fail(`could not install jsdom to drive the DOM: ${err.message}`);
    }
    try {
      return projectRequire("jsdom");
    } catch (err) {
      fail(`jsdom is still not importable after install: ${err.message}`);
    }
  }
}

async function checkInteract() {
  const { JSDOM } = loadJsdom();
  const dom = new JSDOM(
    '<!doctype html><html><body><div id="root"></div></body></html>',
    { pretendToBeVisual: true, url: "http://localhost/" },
  );
  const { window } = dom;
  // Set before React is imported: react-dom reads the globals at module
  // scope to decide it is in a browser.
  for (const key of ["window", "document", "navigator", "HTMLElement",
                     "Element", "Node", "Event", "MouseEvent",
                     "HTMLInputElement", "getComputedStyle",
                     "requestAnimationFrame", "cancelAnimationFrame"]) {
    if (window[key] === undefined) continue;
    try {
      globalThis[key] = window[key];
    } catch {
      // Node 22 defines `navigator` on globalThis as a getter with no
      // setter, so a plain assignment throws rather than shadowing it.
      Object.defineProperty(globalThis, key, {
        value: window[key], configurable: true, writable: true,
      });
    }
  }
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;

  const { Component, server } = await loadComponent();
  const reactNs = await projectImport("react");
  const React = reactNs.default ?? reactNs;
  const clientNs = await projectImport("react-dom/client");
  const createRoot = pick(clientNs, "createRoot");
  const act = typeof React.act === "function" ? React.act : null;

  const done = async (fn) => {
    if (act) {
      await act(async () => { await fn(); });
    } else {
      await fn();
      await new Promise((r) => setTimeout(r, 20));
    }
  };

  const container = window.document.getElementById("root");
  const root = createRoot(container);
  const bail = async (msg) => { await server.close(); fail(msg); };

  const q = (id) => container.querySelector(`[data-testid="${id}"]`);
  const items = () => Array.from(
    container.querySelectorAll('[data-testid="list"] li'));
  const texts = () => items().map((li) => li.textContent.trim());
  const click = (el) => el.dispatchEvent(
    new window.MouseEvent("click", { bubbles: true, cancelable: true }));

  try {
    await done(async () => {
      root.render(React.createElement(Component,
        { initialTexts: ["alpha", "beta"] }));
    });
  } catch (err) {
    await bail(`mounting TodoApp in a DOM raised ${err.message}`);
  }

  if (items().length !== 2) {
    await bail(`mounted with two initialTexts and rendered ` +
               `${items().length} list items`);
  }
  if (!q("remaining") || !/\b2\b/.test(q("remaining").textContent)) {
    await bail(`data-testid="remaining" reads ` +
               `${JSON.stringify(q("remaining")?.textContent)} with two ` +
               "todos outstanding; it must contain the count");
  }

  // -- add --------------------------------------------------------
  const input = q("new-todo");
  if (!input) await bail('there is no data-testid="new-todo" input');
  const setValue = Object.getOwnPropertyDescriptor(
    window.HTMLInputElement.prototype, "value").set;
  await done(async () => {
    setValue.call(input, "gamma");
    input.dispatchEvent(new window.Event("input", { bubbles: true }));
  });
  await done(async () => { click(q("add")); });
  if (!texts().some((t) => t.includes("gamma"))) {
    await bail(`clicking add with "gamma" typed left the list as ` +
               `${JSON.stringify(texts())}`);
  }
  if (!/\b3\b/.test(q("remaining").textContent)) {
    await bail(`after adding a third todo, remaining reads ` +
               `${JSON.stringify(q("remaining").textContent)}`);
  }
  if (input.value !== "") {
    await bail(`the new-todo box still reads ${JSON.stringify(input.value)} ` +
               "after adding; it must clear");
  }
  await done(async () => { click(q("add")); });
  if (items().length !== 3) {
    await bail("clicking add with an empty box added a todo; a blank " +
               "text must be ignored");
  }

  // -- toggle -----------------------------------------------------
  const firstId = items()[0].querySelector('[data-testid^="toggle-"]')
    ?.getAttribute("data-testid")?.slice("toggle-".length);
  if (!firstId) {
    await bail('the first list item has no data-testid="toggle-<id>"');
  }
  await done(async () => { click(q(`toggle-${firstId}`)); });
  if (!/\b2\b/.test(q("remaining").textContent)) {
    await bail(`toggling one of three todos left remaining reading ` +
               `${JSON.stringify(q("remaining").textContent)}; expected 2`);
  }

  // -- filters ----------------------------------------------------
  await done(async () => { click(q("filter-active")); });
  if (items().length !== 2) {
    await bail(`the "active" filter shows ${items().length} of 3 todos ` +
               "with one done; expected 2");
  }
  await done(async () => { click(q("filter-done")); });
  if (items().length !== 1) {
    await bail(`the "done" filter shows ${items().length} todos with one ` +
               "done; expected 1");
  }
  await done(async () => { click(q("filter-all")); });
  if (items().length !== 3) {
    await bail(`the "all" filter shows ${items().length} of 3 todos`);
  }

  // -- remove -----------------------------------------------------
  const before = texts();
  const secondId = items()[1].querySelector('[data-testid^="remove-"]')
    ?.getAttribute("data-testid")?.slice("remove-".length);
  if (!secondId) {
    await bail('a list item has no data-testid="remove-<id>" button');
  }
  await done(async () => { click(q(`remove-${secondId}`)); });
  const after = texts();
  if (after.length !== 2) {
    await bail(`removing one of three todos left ${after.length}: ` +
               `${JSON.stringify(after)}`);
  }
  if (JSON.stringify(after) !==
      JSON.stringify([before[0], before[2]])) {
    await bail(`removing the middle todo left ${JSON.stringify(after)} ` +
               `from ${JSON.stringify(before)} — the wrong one went`);
  }

  await server.close();
  ok("add, toggle, the three filters and remove all drive the real DOM");
}

// -- dispatch ---------------------------------------------------------

const CHECKS = {
  build: checkBuild,
  store: checkStore,
  render: checkRender,
  interact: checkInteract,
};

const which = process.argv[2];
if (!which || !(which in CHECKS)) {
  console.error(`usage: ${path.basename(process.argv[1])} ` +
                `{${Object.keys(CHECKS).join("|")}}`);
  process.exit(1);
}
try {
  await CHECKS[which]();
} catch (err) {
  fail(`the ${which} probe raised ${err?.stack || err}`);
}
