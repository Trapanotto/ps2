// Zero-dependency static file server for the web/ directory.
// Usage: node web/serve.mjs [port] [--mount /prefix=dir ...] [--save /prefix=dir]   (port:
// argv[2], else env PORT, else 8080). A mount serves a local directory under a URL prefix (tests
// only, e.g. GS recordings from target/ for gputest.html; nothing outside web/ is published).
// --save accepts PUT requests of PNG / text files (plain names, at most 64 MB) under the prefix
// and writes them into the directory (test result images of gputest.html).

import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.dirname(fileURLToPath(import.meta.url));
const port = Number(process.argv[2] || process.env.PORT || 8080);
const mounts = [];
let save = null;
for (let i = 3; i < process.argv.length; i++) {
  if ((process.argv[i] === '--mount' || process.argv[i] === '--save') && process.argv[i + 1]) {
    const isSave = process.argv[i] === '--save';
    const arg = process.argv[++i];
    const k = arg.indexOf('=');
    const m = { prefix: arg.slice(0, k).replace(/\/+$/, ''), dir: path.resolve(arg.slice(k + 1)) };
    if (isSave) save = m;
    else mounts.push(m);
  }
}

// PUT <save prefix>/<name>.png|.txt: store the request body in the save directory.
function handleSave(req, res) {
  let urlPath;
  try {
    urlPath = decodeURIComponent(new URL(req.url, 'http://localhost').pathname);
  } catch {
    return send(res, 400, 'Bad Request');
  }
  const name = urlPath.slice(save.prefix.length + 1);
  if (!urlPath.startsWith(save.prefix + '/') || !/^[\w.-]+\.(png|txt)$/.test(name)) return send(res, 403, 'Forbidden');
  const chunks = [];
  let size = 0;
  req.on('data', (c) => {
    size += c.length;
    if (size > 64 << 20) req.destroy();
    else chunks.push(c);
  });
  req.on('end', () => {
    fs.mkdirSync(save.dir, { recursive: true });
    fs.writeFileSync(path.join(save.dir, name), Buffer.concat(chunks));
    send(res, 200, 'OK');
  });
}

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.htm': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.elf': 'application/octet-stream',
  '.bin': 'application/octet-stream',
  '.png': 'image/png',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
  '.txt': 'text/plain; charset=utf-8',
};

function send(res, status, text) {
  res.writeHead(status, { 'Content-Type': 'text/plain; charset=utf-8', 'Cache-Control': 'no-store' });
  res.end(text);
}

const server = http.createServer((req, res) => {
  if (save && req.method === 'PUT') return handleSave(req, res);
  if (req.method !== 'GET' && req.method !== 'HEAD') {
    res.writeHead(405, { Allow: 'GET, HEAD' });
    res.end();
    return;
  }

  let urlPath;
  try {
    urlPath = decodeURIComponent(new URL(req.url, 'http://localhost').pathname);
  } catch {
    return send(res, 400, 'Bad Request');
  }
  if (urlPath.includes('\0')) return send(res, 400, 'Bad Request');

  // Resolve inside root (or a mount) only (path traversal protection).
  let base = root;
  for (const m of mounts) {
    if (urlPath.startsWith(m.prefix + '/')) {
      base = m.dir;
      urlPath = urlPath.slice(m.prefix.length);
      break;
    }
  }
  let filePath = path.resolve(base, '.' + path.posix.normalize('/' + urlPath));
  if (filePath !== base && !filePath.startsWith(base + path.sep)) {
    return send(res, 403, 'Forbidden');
  }

  let stat;
  try {
    stat = fs.statSync(filePath);
    if (stat.isDirectory()) {
      filePath = path.join(filePath, 'index.html');
      stat = fs.statSync(filePath);
    }
  } catch {
    return send(res, 404, 'Not Found');
  }
  if (!stat.isFile()) return send(res, 404, 'Not Found');

  const type = MIME[path.extname(filePath).toLowerCase()] || 'application/octet-stream';
  res.writeHead(200, {
    'Content-Type': type,
    'Content-Length': stat.size,
    'Cache-Control': 'no-store',
  });
  if (req.method === 'HEAD') {
    res.end();
    return;
  }
  const stream = fs.createReadStream(filePath);
  stream.on('error', () => res.destroy());
  stream.pipe(res);
});

server.on('error', (err) => {
  console.error(err.code === 'EADDRINUSE' ? `Port ${port} ist belegt.` : err.message);
  process.exit(1);
});

server.listen(port, () => {
  console.log(`PS2-Web-Frontend: http://localhost:${port}/  (Verzeichnis: ${root})`);
});
