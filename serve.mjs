#!/usr/bin/env node
// Local static server for ScanFeuille Web (no dependencies).
//   node serve.mjs            → https://<ip-du-mac>:8443  (camera works on the phone, same Wi-Fi)
//                               http://localhost:8080      (desktop testing)
// A self-signed certificate is created on first run in .cert/ (needs openssl, present on macOS).
import { createServer as createHttps } from 'node:https';
import { createServer as createHttp } from 'node:http';
import { readFile, stat, mkdir } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { networkInterfaces } from 'node:os';
import { extname, join, normalize, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { gzipSync } from 'node:zlib';

const ROOT = dirname(fileURLToPath(import.meta.url));
const HTTPS_PORT = Number(process.env.HTTPS_PORT || 8443), HTTP_PORT = Number(process.env.PORT || 8080);
const TYPES = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8', '.json': 'application/json', '.webmanifest': 'application/manifest+json',
  '.png': 'image/png', '.svg': 'image/svg+xml', '.wasm': 'application/wasm', '.onnx': 'application/octet-stream',
  '.bin': 'application/octet-stream', '.ico': 'image/x-icon',
};
const gzCache = new Map();

const ips = Object.values(networkInterfaces()).flat().filter(i => i && i.family === 'IPv4' && !i.internal).map(i => i.address);

async function handler(req, res) {
  try {
    const path = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    let file = normalize(join(ROOT, path));
    if (!file.startsWith(ROOT) || /\/\.(cert|git)/.test(file)) { res.writeHead(403).end(); return; }
    let st = await stat(file).catch(() => null);
    if (st?.isDirectory()) { file = join(file, 'index.html'); st = await stat(file); }
    let body = await readFile(file);
    const type = TYPES[extname(file)] || 'application/octet-stream';
    const headers = {
      'Content-Type': type,
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
      'Cross-Origin-Resource-Policy': 'same-origin',
      'Cache-Control': 'no-cache',   // the service worker does the offline caching (keyed by version)
    };
    // gzip text and wasm (the 28 MB runtime shrinks to ~7 MB); the int8 model barely compresses, keep it raw.
    if (/gzip/.test(req.headers['accept-encoding'] || '') && /text|json|wasm|manifest/.test(type)) {
      const key = `${file}:${st.mtimeMs}`;
      if (!gzCache.has(key)) gzCache.set(key, gzipSync(body, { level: 6 }));
      body = gzCache.get(key);
      headers['Content-Encoding'] = 'gzip';
    }
    headers['Content-Length'] = body.length;
    res.writeHead(200, headers);
    res.end(req.method === 'HEAD' ? undefined : body);
  } catch {
    res.writeHead(404, { 'Content-Type': 'text/plain' }).end('Not found');
  }
}

async function cert() {
  const dir = join(ROOT, '.cert');
  const key = join(dir, 'key.pem'), crt = join(dir, 'cert.pem');
  if (!existsSync(key)) {
    await mkdir(dir, { recursive: true });
    const san = ['DNS:localhost', 'IP:127.0.0.1', ...ips.map(ip => `IP:${ip}`)].join(',');
    execFileSync('openssl', ['req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-keyout', key, '-out', crt, '-days', '825',
      '-subj', '/CN=ScanFeuille local', '-addext', `subjectAltName=${san}`], { stdio: 'ignore' });
  }
  return { key: await readFile(key), cert: await readFile(crt) };
}

createHttp(handler).listen(HTTP_PORT, () => console.log(`  Ordinateur : http://localhost:${HTTP_PORT}`));
try {
  createHttps(await cert(), handler).listen(HTTPS_PORT, '0.0.0.0', () => {
    console.log('  Téléphone (même Wi-Fi) :');
    for (const ip of ips) console.log(`    https://${ip}:${HTTPS_PORT}`);
    console.log('  (certificat local : acceptez l’avertissement « connexion non privée » → Afficher les détails → visiter ce site)');
  });
} catch (e) {
  console.warn('HTTPS indisponible (openssl ?) :', e.message);
}
