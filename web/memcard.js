// Memory cards in the browser: persistence in IndexedDB (worker side) and the small UI panel
// (main-thread side). One module, imported by worker.js and main.js.
//
// Worker side:  const mc = createMemcardHost({ getEx, post });
//   mc.beforeBoot()   call before the machine is re-created (pulls the card contents out of wasm)
//   mc.afterBoot()    call after the machine exists again (re-inserts the cards)
//   mc.tick()         call every few hundred ms (debounced save after writes stop)
//   mc.handle(msg)    returns true for the messages of this module ('mc' / 'mcFlush')
// Main side:    const ui = initMemcardUI(worker);  ui.onMessage(msg) returns true for 'mc*' messages.
//
// Messages main -> worker: {type:'mc', op:'toggle'|'new'|'import'|'export', slot, data?}, {type:'mcFlush'}
// Messages worker -> main: {type:'mcstate', slots:[{inserted, stored, status, savedAt}], ok}
//                          {type:'mcexport', slot, data}
//
// Stored image format: raw `.ps2` (16384 pages x 528 bytes = 8,650,752 bytes), the same file
// the import / export buttons use.

const DB_NAME = 'ps2-memcards';
const STORE = 'cards';
const SLOTS = 2;
const IMAGE_SIZE = 528 * 16384;
const SAVE_DELAY_MS = 1500;

// ---------------------------------------------------------------- IndexedDB helpers

function idbOpen() {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      reject(new Error('IndexedDB nicht verfügbar'));
      return;
    }
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error || new Error('IndexedDB-Fehler'));
  });
}

function idbRequest(db, mode, fn) {
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, mode);
    const out = fn(tx.objectStore(STORE));
    tx.oncomplete = () => resolve(out && 'result' in out ? out.result : undefined);
    tx.onerror = () => reject(tx.error || new Error('IndexedDB-Transaktion fehlgeschlagen'));
    tx.onabort = () => reject(tx.error || new Error('IndexedDB-Transaktion abgebrochen'));
  });
}

const timeText = (t) => new Date(t).toLocaleTimeString('de-DE');

// ---------------------------------------------------------------- worker side

export function createMemcardHost({ getEx, post }) {
  const slots = Array.from({ length: SLOTS }, () => ({
    inserted: false, // card is in the slot (persisted choice)
    image: null, // Uint8Array copy used to (re)insert after a machine reset; null: none stored
    lastGen: 0,
    pending: false,
    lastChange: 0,
    savedAt: 0,
    status: '',
  }));
  let db = null;
  let dbError = '';
  let loaded = false;
  const loading = idbOpen()
    .then(async (d) => {
      db = d;
      const meta = await idbRequest(db, 'readonly', (s) => s.get('meta'));
      for (let i = 0; i < SLOTS; i++) {
        const rec = await idbRequest(db, 'readonly', (s) => s.get(`slot${i}`));
        if (rec && rec.data && rec.data.byteLength === IMAGE_SIZE) {
          slots[i].image = new Uint8Array(rec.data);
          slots[i].savedAt = rec.savedAt || 0;
          slots[i].inserted = !!(meta && meta.inserted && meta.inserted[i]);
          slots[i].status = rec.savedAt ? `Zuletzt gespeichert: ${timeText(rec.savedAt)}` : '';
        }
      }
    })
    .catch((e) => {
      dbError = e.message || String(e);
    })
    .finally(() => {
      loaded = true;
      insertAll();
      postState();
    });

  const ex = () => getEx();
  const have = () => !!ex() && typeof ex().ps2_mc_insert === 'function';

  function postState() {
    post({
      type: 'mcstate',
      ok: !dbError,
      error: dbError,
      slots: slots.map((s) => ({
        inserted: s.inserted,
        stored: !!s.image,
        status: s.status,
        savedAt: s.savedAt,
      })),
    });
  }

  function withImage(bytes, fn) {
    const e = ex();
    const ptr = e.ps2_alloc(bytes.length);
    try {
      new Uint8Array(e.memory.buffer, ptr, bytes.length).set(bytes);
      return fn(ptr, bytes.length);
    } finally {
      e.ps2_free(ptr, bytes.length);
    }
  }

  // Current contents of the card in wasm as a fresh copy (null: slot empty).
  function pull(slot) {
    const e = ex();
    if (!have() || !e.ps2_mc_present(slot)) return null;
    const ptr = e.ps2_mc_ptr(slot);
    const size = e.ps2_mc_size(slot);
    return new Uint8Array(e.memory.buffer, ptr, size).slice();
  }

  function insertSlot(slot) {
    const s = slots[slot];
    if (!have() || !s.inserted || !s.image) return;
    const rc = withImage(s.image, (p, n) => ex().ps2_mc_insert(slot, p, n));
    if (rc !== 0) {
      s.inserted = false;
      s.status = 'Kartenabbild ungültig';
    } else {
      s.lastGen = ex().ps2_mc_generation(slot);
    }
  }

  function insertAll() {
    for (let i = 0; i < SLOTS; i++) insertSlot(i);
  }

  async function persist(slot, bytes) {
    const s = slots[slot];
    if (!db) {
      s.status = `Nicht gespeichert (${dbError || 'kein Speicher'})`;
      return false;
    }
    try {
      const savedAt = Date.now();
      await idbRequest(db, 'readwrite', (st) => st.put({ data: bytes.buffer, savedAt }, `slot${slot}`));
      await idbRequest(db, 'readwrite', (st) =>
        st.put({ inserted: slots.map((x) => x.inserted) }, 'meta'),
      );
      s.savedAt = savedAt;
      s.status = `Zuletzt gespeichert: ${timeText(savedAt)}`;
      return true;
    } catch (e) {
      s.status = `Speichern fehlgeschlagen: ${e.message || e}`;
      return false;
    }
  }

  async function saveSlot(slot) {
    const s = slots[slot];
    const img = pull(slot);
    if (!img) return;
    s.pending = false;
    s.image = img;
    if (have()) ex().ps2_mc_clear_dirty(slot);
    s.status = 'Speichern ...';
    postState();
    await persist(slot, img.slice()); // the stored copy must not alias `s.image`
    postState();
  }

  function saveMeta() {
    if (!db) return Promise.resolve();
    return idbRequest(db, 'readwrite', (st) => st.put({ inserted: slots.map((x) => x.inserted) }, 'meta')).catch(
      () => {},
    );
  }

  async function op(msg) {
    await loading;
    const slot = msg.slot | 0;
    if (slot < 0 || slot >= SLOTS) return;
    const s = slots[slot];
    if (!have()) {
      s.status = 'Dieser Emulatorkern kennt keine Speicherkarten (ps2_core.wasm neu bauen).';
      postState();
      return;
    }
    switch (msg.op) {
      case 'toggle':
        if (s.inserted) {
          if (s.pending) await saveSlot(slot);
          ex().ps2_mc_eject(slot);
          s.inserted = false;
          s.status = s.savedAt ? `Ausgeworfen. Zuletzt gespeichert: ${timeText(s.savedAt)}` : 'Ausgeworfen';
          await saveMeta();
        } else {
          if (!s.image) {
            ex().ps2_mc_new(slot, 1);
            s.image = pull(slot);
            s.inserted = true;
            await persist(slot, s.image.slice());
          } else {
            s.inserted = true;
            insertSlot(slot);
            await saveMeta();
          }
        }
        break;
      case 'new':
        ex().ps2_mc_new(slot, 1);
        s.image = pull(slot);
        s.inserted = true;
        s.pending = false;
        s.lastGen = ex().ps2_mc_generation(slot);
        await persist(slot, s.image.slice());
        break;
      case 'import': {
        const bytes = new Uint8Array(msg.data);
        const rc = withImage(bytes, (p, n) => ex().ps2_mc_insert(slot, p, n));
        if (rc !== 0) {
          s.status = `Import fehlgeschlagen: kein Kartenabbild (erwartet 8.650.752 Bytes .ps2 oder 8.388.608 Bytes roh, erhalten ${bytes.length})`;
        } else {
          s.image = pull(slot);
          s.inserted = true;
          s.pending = false;
          s.lastGen = ex().ps2_mc_generation(slot);
          await persist(slot, s.image.slice());
        }
        break;
      }
      case 'export': {
        const img = s.inserted ? pull(slot) || s.image : s.image;
        if (!img) {
          s.status = 'Keine Karte zum Exportieren.';
        } else {
          const copy = img.slice();
          post({ type: 'mcexport', slot, data: copy.buffer }, [copy.buffer]);
        }
        break;
      }
      default:
        break;
    }
    postState();
  }

  return {
    handle(msg) {
      if (msg.type === 'mc') {
        op(msg).catch((e) => {
          slots[msg.slot | 0].status = `Fehler: ${e.message || e}`;
          postState();
        });
        return true;
      }
      if (msg.type === 'mcFlush') {
        this.flush();
        return true;
      }
      return false;
    },
    beforeBoot() {
      // The machine is about to be re-created: keep the card contents.
      if (!have()) return;
      for (let i = 0; i < SLOTS; i++) {
        const img = pull(i);
        if (img) slots[i].image = img;
      }
    },
    afterBoot() {
      if (loaded) insertAll();
      postState();
    },
    tick() {
      if (!loaded || !have()) return;
      const now = performance.now();
      for (let i = 0; i < SLOTS; i++) {
        const s = slots[i];
        if (!s.inserted || !ex().ps2_mc_present(i)) continue;
        const gen = ex().ps2_mc_generation(i);
        if (gen !== s.lastGen) {
          s.lastGen = gen;
          s.lastChange = now;
          if (!s.pending) {
            s.pending = true;
            s.status = 'Änderungen noch nicht gespeichert ...';
            postState();
          }
        }
        if (s.pending && now - s.lastChange >= SAVE_DELAY_MS) saveSlot(i);
      }
    },
    flush() {
      if (!loaded || !have()) return;
      for (let i = 0; i < SLOTS; i++) {
        if (slots[i].inserted && slots[i].pending) saveSlot(i);
      }
    },
  };
}

// ---------------------------------------------------------------- main-thread UI

export function initMemcardUI(worker) {
  const root = document.getElementById('memcards');
  if (!root) return { onMessage: () => false };
  root.innerHTML = '';
  const rows = [];
  for (let i = 0; i < SLOTS; i++) {
    const row = document.createElement('div');
    row.className = 'mcrow';
    row.innerHTML =
      `<b class="mcname">Slot ${i + 1}</b> ` +
      '<span class="mcstate">–</span> ' +
      '<button type="button" data-act="toggle">Karte einlegen</button> ' +
      '<button type="button" data-act="new">Neue Karte</button> ' +
      '<button type="button" data-act="import">Importieren</button> ' +
      '<button type="button" data-act="export">Exportieren</button> ' +
      '<input type="file" class="hidden" accept=".ps2,.mc2,.mcd,.bin,.vmc,application/octet-stream"> ' +
      '<span class="note mcstatus" role="status" aria-live="polite"></span>';
    root.appendChild(row);
    const input = row.querySelector('input');
    row.addEventListener('click', (ev) => {
      const act = ev.target && ev.target.dataset && ev.target.dataset.act;
      if (!act) return;
      if (act === 'import') {
        input.click();
      } else if (act === 'new') {
        const r = rows[i];
        if (r.stored && !confirm(`Slot ${i + 1}: Die gespeicherte Karte wird durch eine neue, leere Karte ersetzt. Fortfahren?`)) return;
        worker.postMessage({ type: 'mc', op: 'new', slot: i });
      } else {
        worker.postMessage({ type: 'mc', op: act, slot: i });
      }
    });
    input.addEventListener('change', async () => {
      const file = input.files[0];
      input.value = '';
      if (!file) return;
      if (rows[i].stored && !confirm(`Slot ${i + 1}: Die gespeicherte Karte wird durch ${file.name} ersetzt. Fortfahren?`)) return;
      const data = await file.arrayBuffer();
      worker.postMessage({ type: 'mc', op: 'import', slot: i, data }, [data]);
    });
    rows.push({
      stateEl: row.querySelector('.mcstate'),
      toggle: row.querySelector('[data-act=toggle]'),
      exportBtn: row.querySelector('[data-act=export]'),
      statusEl: row.querySelector('.mcstatus'),
      stored: false,
    });
  }

  // Save what is pending when the page goes away.
  const flush = () => worker.postMessage({ type: 'mcFlush' });
  window.addEventListener('pagehide', flush);
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') flush();
  });

  return {
    onMessage(msg) {
      if (msg.type === 'mcstate') {
        msg.slots.forEach((s, i) => {
          const r = rows[i];
          r.stored = s.stored;
          r.stateEl.textContent = s.inserted ? 'eingelegt' : 'leer';
          r.toggle.textContent = s.inserted ? 'Karte auswerfen' : 'Karte einlegen';
          r.exportBtn.disabled = !s.stored;
          r.statusEl.textContent = s.status || (msg.ok ? '' : `Speicher im Browser nicht verfügbar: ${msg.error}`);
        });
        return true;
      }
      if (msg.type === 'mcexport') {
        const blob = new Blob([msg.data], { type: 'application/octet-stream' });
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = `memcard-slot${msg.slot + 1}.ps2`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(a.href), 10000);
        return true;
      }
      return false;
    },
  };
}
