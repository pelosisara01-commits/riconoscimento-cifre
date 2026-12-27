// Stessi calcoli di rete.py, in JavaScript: ReLU nello strato nascosto, softmax in uscita.
function strato(x, W, b) {
  return b.map((bias, j) => x.reduce((somma, v, i) => somma + v * W[i][j], bias));
}

function prevedi(x, m) {
  const a1 = strato(x, m.W1, m.b1).map((v) => Math.max(0, v));
  const z = strato(a1, m.W2, m.b2);
  const max = Math.max(...z);
  const e = z.map((v) => Math.exp(v - max));
  const somma = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / somma);
}

// Trasforma il disegno (griglia lato x lato, 1 = inchiostro) nel formato del dataset:
// ritaglia, centra in 32x32 e conta i pixel accesi in ogni blocco 4x4. Risultato: 8x8.
function preparaImmagine(pixel, lato) {
  let x0 = lato, y0 = lato, x1 = -1, y1 = -1;
  for (let y = 0; y < lato; y++) {
    for (let x = 0; x < lato; x++) {
      if (!pixel[y * lato + x]) continue;
      x0 = Math.min(x0, x); x1 = Math.max(x1, x);
      y0 = Math.min(y0, y); y1 = Math.max(y1, y);
    }
  }
  if (x1 < 0) return null; // tela vuota
  const larghezza = x1 - x0 + 1, altezza = y1 - y0 + 1;
  const scala = Math.max(larghezza, altezza) / 32;
  const margineX = (32 - larghezza / scala) / 2, margineY = (32 - altezza / scala) / 2;
  const griglia = new Array(64).fill(0);
  for (let y = 0; y < 32; y++) {
    for (let x = 0; x < 32; x++) {
      const sx = Math.floor(x0 + (x + 0.5 - margineX) * scala);
      const sy = Math.floor(y0 + (y + 0.5 - margineY) * scala);
      if (sx < x0 || sx > x1 || sy < y0 || sy > y1) continue;
      if (pixel[sy * lato + sx]) griglia[(y >> 2) * 8 + (x >> 2)] += 1 / 16;
    }
  }
  return griglia;
}

if (typeof module !== "undefined") module.exports = { prevedi, preparaImmagine };
