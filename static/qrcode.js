/* Offline ISO 18004 QR Code generator (Byte mode, ECC Level L, Versions 1-4, up to 78 bytes).
 * Zero external dependencies / CDN so QR works in offline AP mode (192.168.4.1).
 */
(function (global) {
  "use strict";

  // Version 1..4 parameters for ECC Level L (single RS block for all V1..V4-L)
  // [version, size, totalCodewords, eccCodewords, alignCenter (0 = none)]
  const VERSIONS = [
    null,
    [1, 21, 26, 7, 0],
    [2, 25, 44, 10, 18],
    [3, 29, 70, 15, 22],
    [4, 33, 100, 20, 26],
  ];

  // GF(256) with primitive polynomial 0x11D
  const EXP = new Uint8Array(512);
  const LOG = new Uint8Array(256);
  (function initGF() {
    let x = 1;
    for (let i = 0; i < 255; i++) {
      EXP[i] = x;
      LOG[x] = i;
      x <<= 1;
      if (x & 0x100) x ^= 0x11d;
    }
    for (let i = 255; i < 512; i++) EXP[i] = EXP[i - 255];
  })();

  function gfMul(a, b) {
    return a === 0 || b === 0 ? 0 : EXP[LOG[a] + LOG[b]];
  }

  function rsGenerator(degree) {
    let poly = [1];
    for (let i = 0; i < degree; i++) {
      const next = new Array(poly.length + 1).fill(0);
      const root = EXP[i];
      for (let j = 0; j < poly.length; j++) {
        next[j] ^= poly[j];
        next[j + 1] ^= gfMul(poly[j], root);
      }
      poly = next;
    }
    return poly;
  }

  function rsRemainder(data, eccLen) {
    const gen = rsGenerator(eccLen);
    const res = new Uint8Array(eccLen);
    for (let i = 0; i < data.length; i++) {
      const factor = data[i] ^ res[0];
      for (let j = 0; j < eccLen - 1; j++) res[j] = res[j + 1];
      res[eccLen - 1] = 0;
      if (factor !== 0) {
        for (let j = 0; j < eccLen; j++) {
          res[j] ^= gfMul(gen[j + 1], factor);
        }
      }
    }
    return res;
  }

  function formatBits(eccIndicator2Bit, maskPattern3Bit) {
    const data = ((eccIndicator2Bit & 3) << 3) | (maskPattern3Bit & 7);
    let rem = data << 10;
    const poly = 0x537;
    for (let bit = 14; bit >= 10; bit--) {
      if (rem & (1 << bit)) rem ^= poly << (bit - 10);
    }
    return ((data << 10) | rem) ^ 0x5412;
  }

  function encodeQrMatrix(text) {
    const bytes = new TextEncoder().encode(String(text || ""));
    let vInfo = null;
    for (let v = 1; v < VERSIONS.length; v++) {
      const dataCap = VERSIONS[v][2] - VERSIONS[v][3];
      if (bytes.length + 2 <= dataCap) {
        vInfo = VERSIONS[v];
        break;
      }
    }
    if (!vInfo) {
      throw new Error("QR payload too long (max 78 bytes)");
    }

    const [, size, totalCw, eccCw, alignPos] = vInfo;
    const dataCw = totalCw - eccCw;

    // Bit buffer: mode=0100 (Byte), len (8 bits for V1-9), payload bytes, terminator, pad
    const bits = [];
    const pushBits = (val, n) => {
      for (let i = n - 1; i >= 0; i--) bits.push((val >> i) & 1);
    };
    pushBits(0b0100, 4);
    pushBits(bytes.length, 8);
    for (let i = 0; i < bytes.length; i++) pushBits(bytes[i], 8);
    const maxBits = dataCw * 8;
    const term = Math.min(4, maxBits - bits.length);
    pushBits(0, term);
    while (bits.length % 8 !== 0) bits.push(0);

    const dataBytes = new Uint8Array(dataCw);
    for (let i = 0; i < bits.length / 8; i++) {
      let b = 0;
      for (let k = 0; k < 8; k++) b = (b << 1) | bits[i * 8 + k];
      dataBytes[i] = b;
    }
    let padIdx = 0;
    for (let i = bits.length / 8; i < dataCw; i++) {
      dataBytes[i] = padIdx % 2 === 0 ? 0xec : 0x11;
      padIdx++;
    }

    const eccBytes = rsRemainder(dataBytes, eccCw);
    const codewords = new Uint8Array(totalCw);
    codewords.set(dataBytes, 0);
    codewords.set(eccBytes, dataCw);

    // Build module & reserved-function grids
    const modules = Array.from({ length: size }, () => new Uint8Array(size));
    const isFunc = Array.from({ length: size }, () => new Uint8Array(size));

    const setMod = (r, c, dark) => {
      if (r < 0 || r >= size || c < 0 || c >= size) return;
      modules[r][c] = dark ? 1 : 0;
      isFunc[r][c] = 1;
    };

    const drawFinder = (r0, c0) => {
      for (let dr = -1; dr <= 7; dr++) {
        for (let dc = -1; dc <= 7; dc++) {
          const r = r0 + dr;
          const c = c0 + dc;
          if (r < 0 || r >= size || c < 0 || c >= size) continue;
          const inBox = dr >= 0 && dr <= 6 && dc >= 0 && dc <= 6;
          const border = dr === 0 || dr === 6 || dc === 0 || dc === 6;
          const core = dr >= 2 && dr <= 4 && dc >= 2 && dc <= 4;
          setMod(r, c, inBox && (border || core));
        }
      }
    };

    drawFinder(0, 0);
    drawFinder(0, size - 7);
    drawFinder(size - 7, 0);

    // Timing patterns
    for (let i = 8; i < size - 8; i++) {
      setMod(6, i, i % 2 === 0);
      setMod(i, 6, i % 2 === 0);
    }

    // Alignment pattern (V2..V4 have single center at (alignPos, alignPos))
    if (alignPos > 0) {
      for (let dr = -2; dr <= 2; dr++) {
        for (let dc = -2; dc <= 2; dc++) {
          const d = Math.max(Math.abs(dr), Math.abs(dc));
          setMod(alignPos + dr, alignPos + dc, d !== 1);
        }
      }
    }

    // Reserve format info areas + dark module
    for (let i = 0; i <= 8; i++) {
      if (i !== 6) {
        isFunc[8][i] = 1;
        isFunc[i][8] = 1;
      }
    }
    for (let i = size - 8; i < size; i++) {
      isFunc[8][i] = 1;
      isFunc[i][8] = 1;
    }
    setMod(size - 8, 8, true);

    // Place data bits (right-to-left 2-col zig-zag) & apply mask 0: (r + c) % 2 === 0
    const maskId = 0;
    let bitIdx = 0;
    const totalBits = codewords.length * 8;
    let upward = true;
    for (let right = size - 1; right >= 1; right -= 2) {
      if (right === 6) right = 5;
      for (let step = 0; step < size; step++) {
        const r = upward ? size - 1 - step : step;
        for (let dx = 0; dx < 2; dx++) {
          const c = right - dx;
          if (isFunc[r][c]) continue;
          let bit = 0;
          if (bitIdx < totalBits) {
            bit = (codewords[bitIdx >> 3] >> (7 - (bitIdx & 7))) & 1;
            bitIdx++;
          }
          const masked = (r + c) % 2 === 0 ? bit ^ 1 : bit;
          modules[r][c] = masked;
        }
      }
      upward = !upward;
    }

    // Write 15-bit format string (ECC L = 0b01, maskId = 0)
    const fmt = formatBits(0b01, maskId);
    for (let i = 0; i < 15; i++) {
      const bit = (fmt >> i) & 1;
      // Vertical + horizontal copy #1 (LSB at (size-1,8) going up, MSB at (8,0) going right)
      if (i < 6) modules[8][i] = (fmt >> (14 - i)) & 1;
      else if (i === 6) modules[8][7] = (fmt >> (14 - i)) & 1;
      else if (i === 7) modules[8][8] = (fmt >> (14 - i)) & 1;
      else if (i === 8) modules[7][8] = (fmt >> (14 - i)) & 1;
      else modules[14 - i][8] = (fmt >> (14 - i)) & 1;

      if (i < 8) modules[8][size - 1 - i] = bit;
      else modules[size - 15 + i][8] = bit;
    }

    return modules;
  }

  function renderQrCanvas(canvas, text, scale = 5) {
    if (!canvas) return false;
    try {
      const mat = encodeQrMatrix(text);
      const n = mat.length;
      const quiet = 4;
      const px = (n + quiet * 2) * scale;
      canvas.width = px;
      canvas.height = px;
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, px, px);
      ctx.fillStyle = "#000000";
      for (let r = 0; r < n; r++) {
        for (let c = 0; c < n; c++) {
          if (mat[r][c]) {
            ctx.fillRect((c + quiet) * scale, (r + quiet) * scale, scale, scale);
          }
        }
      }
      return true;
    } catch (err) {
      console.error("QR render error:", err);
      return false;
    }
  }

  global.encodeQrMatrix = encodeQrMatrix;
  global.renderQrCanvas = renderQrCanvas;
})(window);
