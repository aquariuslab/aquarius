// aquarius computer: offline-first service worker.
//
// `npm run build` rewrites the two marked lines below with the exact list of every file in
// dist/client (HTML shell, JS chunks, CSS, WASM, Linux 6.5.12 runtime image, /visualizer/*)
// and a content hash of that list, so each deploy installs into its own cache.
// Install precaches the whole list atomically: once this worker is active, the computer,
// terminals, Pass H / softerspace runtime, colony suite, and visualizer all load with the
// network severed.

const PRECACHE_VERSION = "8ec0e5d433173cdc"; /*__AQ_PRECACHE_VERSION__*/
const PRECACHE_URLS = ["/apple-touch-icon.png","/assets/aq8r.worker-9zqqLxgj.js","/assets/aquarius-engine-contracts-Cr5eyhyr.js","/assets/aquarius-runtime-core-CgyQQlE7.js","/assets/aquarius-wgsl-Bq577ygu.js","/assets/index-C1P2YHOI.css","/assets/index-i8fZH9Ru.js","/assets/vendor-react-CrowJ5J7.js","/assets/vendor-xterm-D5NOrwd8.js","/assets/vendor-xterm-DDGTF8rc.css","/favicon-16.png","/favicon-32.png","/favicon.ico","/favicon.svg","/icon-192.png","/icon-512.png","/","/llms.txt","/manifest.webmanifest","/robots.txt","/runtime/fixtures/a0-schedule/a0_lut3_schedule.bin","/runtime/fixtures/a0-schedule/a0_lut5_schedule.bin","/runtime/fixtures/a0-schedule/a0_schedule_manifest.json","/runtime/fixtures/a0-schedule/rv32_a0_vec_lop3_inline.h","/runtime/fixtures/boot/Image","/runtime/fixtures/boot/aquarius_16mb.dtb","/runtime/fixtures/disc-layer-015/disc_layer_optics_abi.schema.json","/runtime/fixtures/disc-layer-015/disc_layer_phase_abi.schema.json","/runtime/fixtures/disc-layer-015/disc_layer_phase_abi.v1.json","/runtime/fixtures/disc-layer-015/disc_layer_receipt.schema.json","/runtime/fixtures/disc-layer-015/observed_bpm_analysis.json","/runtime/fixtures/disc-layer-015/physical_disc_layer_receipt.json","/runtime/fixtures/disc-layer-015/validate_abi.mjs","/runtime/fixtures/geometry/cpu_fp32_runtime_receipt.json","/runtime/fixtures/geometry/historical_baselines.json","/runtime/fixtures/geometry/m1_metal_receipt.json","/runtime/fixtures/geometry/pass_d_fib200_init32.bin","/runtime/fixtures/geometry/pass_d_metal_receipt.json","/runtime/fixtures/geometry/pass_d_sig_lam.bin","/runtime/fixtures/geometry/pass_d_sig_psi.bin","/runtime/fixtures/geometry/pass_d_tab_psi_t_f2.bin","/runtime/fixtures/geometry/pass_d_tab_th_f2.bin","/runtime/fixtures/geometry/pass_g_tab_psi.bin","/runtime/fixtures/geometry/pass_g_tab_th.bin","/runtime/fixtures/geometry/pass_gh_metal_receipt.json","/runtime/fixtures/geometry/pass_h_tab_psi.bin","/runtime/fixtures/geometry/pass_h_tab_th.bin","/runtime/fixtures/geometry/tables_manifest.json","/runtime/fixtures/native-evidence/native_reference_registry.json","/runtime/fixtures/rv32-ir/gates_fetch.bin","/runtime/fixtures/rv32-ir/gates_post.bin","/runtime/fixtures/rv32-ir/gates_pre.bin","/runtime/fixtures/rv32-ir/latches.bin","/runtime/fixtures/rv32-ir/levels.json","/runtime/fixtures/rv32-ir/manifest.json","/runtime/fixtures/rv32-ir/rv32-ir.schema.json","/sitemap.xml","/visualizer/apple-touch-icon.png","/visualizer/assets/LiveViewport-BjbkCus_.js","/visualizer/assets/aq8r.worker-CCd2X8_4.js","/visualizer/assets/basis_transcoder-VXdx5NbI.wasm","/visualizer/assets/basis_transcoder-o4Hde_L7.js","/visualizer/assets/cad-viewer-BsvK12ok.js","/visualizer/assets/index-AHQPgvlV.js","/visualizer/assets/index-CyJqqVNu.css","/visualizer/assets/r3f-j7Sdz6P1.js","/visualizer/assets/three-QkpdyY8t.js","/visualizer/bench-ledger.csv","/visualizer/device/aquarius_d12_plates.bin","/visualizer/favicon-16.png","/visualizer/favicon-32.png","/visualizer/favicon.ico","/visualizer/favicon.svg","/visualizer/icon-192.png","/visualizer/icon-512.png","/visualizer/","/visualizer/poster.webp"]; /*__AQ_PRECACHE_MANIFEST__*/

const CACHE_PREFIX = 'aquarius-computer-';
const CACHE_NAME = `${CACHE_PREFIX}${PRECACHE_VERSION}`;
const NAVIGATION_TIMEOUT_MS = 4000;

// Live network routes are never cached: sign-in, httpc egress, wisp relay.
const NETWORK_ONLY_PREFIXES = ['/api/', '/wisp', '/httpc-shell', '/signin', '/signout', '/auth'];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches
      .open(CACHE_NAME)
      .then((cache) =>
        cache.addAll(PRECACHE_URLS.map((url) => new Request(url, { cache: 'reload' })))
      )
      .then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter((key) => key.startsWith(CACHE_PREFIX) && key !== CACHE_NAME)
            .map((key) => caches.delete(key))
        )
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener('message', (event) => {
  if (event.data && event.data.type === 'aq-sw-status') {
    event.source?.postMessage({
      type: 'aq-sw-status',
      version: PRECACHE_VERSION,
      files: PRECACHE_URLS.length,
    });
  }
});

/** Shell document for a navigation: '/visualizer/...' → '/visualizer/', everything else → '/'. */
function shellPathFor(url) {
  return url.pathname.startsWith('/visualizer') ? '/visualizer/' : '/';
}

function fetchWithTimeout(request, ms) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('navigation timeout')), ms);
    fetch(request).then(
      (res) => {
        clearTimeout(timer);
        resolve(res);
      },
      (err) => {
        clearTimeout(timer);
        reject(err);
      }
    );
  });
}

async function handleNavigation(request, url) {
  const cache = await caches.open(CACHE_NAME);
  const shellPath = shellPathFor(url);
  try {
    const res = await fetchWithTimeout(request, NAVIGATION_TIMEOUT_MS);
    if (res && res.ok && !res.redirected && (url.pathname === '/' || url.pathname === '/visualizer/')) {
      cache.put(shellPath, res.clone()).catch(() => undefined);
    }
    return res;
  } catch {
    const cached =
      (await cache.match(url.pathname, { ignoreSearch: true })) ||
      (await cache.match(shellPath, { ignoreSearch: true }));
    return cached || new Response('offline', { status: 503, headers: { 'content-type': 'text/plain' } });
  }
}

async function handleAsset(request) {
  const cache = await caches.open(CACHE_NAME);
  const cached = await cache.match(request, { ignoreSearch: true });
  if (cached) return cached;
  const res = await fetch(request);
  if (res && res.ok && res.type === 'basic') {
    cache.put(request, res.clone()).catch(() => undefined);
  }
  return res;
}

self.addEventListener('fetch', (event) => {
  const request = event.request;
  if (request.method !== 'GET') return;

  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;
  if (NETWORK_ONLY_PREFIXES.some((prefix) => url.pathname.startsWith(prefix))) return;

  if (request.mode === 'navigate') {
    event.respondWith(handleNavigation(request, url));
    return;
  }

  event.respondWith(handleAsset(request));
});
