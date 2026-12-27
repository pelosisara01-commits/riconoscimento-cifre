const tela = document.getElementById("tela");
const penna = tela.getContext("2d", { willReadFrequently: true });
const barre = document.getElementById("barre");
const esito = document.getElementById("esito");
let disegna = false;

document.getElementById("accuratezza").textContent =
  (MODELLO.accuratezza * 100).toFixed(1).replace(".", ",") + "%";

for (let c = 0; c < 10; c++) {
  barre.insertAdjacentHTML("beforeend",
    `<li><span>${c}</span><div class="pista"><div class="barra"></div></div><span class="valore">0%</span></li>`);
}

function pulisci() {
  penna.clearRect(0, 0, tela.width, tela.height);
  esito.textContent = "Disegna una cifra";
  mostra(new Array(10).fill(0));
}

function mostra(probabilita) {
  [...barre.children].forEach((riga, c) => {
    const percento = Math.round(probabilita[c] * 100);
    riga.querySelector(".barra").style.width = percento + "%";
    riga.querySelector(".valore").textContent = percento + "%";
  });
}

function riconosci() {
  const dati = penna.getImageData(0, 0, tela.width, tela.height).data;
  const pixel = [];
  for (let i = 3; i < dati.length; i += 4) pixel.push(dati[i] > 100 ? 1 : 0);
  const immagine = preparaImmagine(pixel, tela.width);
  if (!immagine) return;
  const probabilita = prevedi(immagine, MODELLO);
  mostra(probabilita);
  esito.textContent = "Secondo la rete è un " + probabilita.indexOf(Math.max(...probabilita));
}

function punto(evento) {
  const r = tela.getBoundingClientRect();
  return [(evento.clientX - r.left) * tela.width / r.width, (evento.clientY - r.top) * tela.height / r.height];
}

tela.addEventListener("pointerdown", (e) => {
  disegna = true;
  tela.setPointerCapture(e.pointerId);
  penna.lineWidth = 24; penna.lineCap = penna.lineJoin = "round";
  penna.strokeStyle = "#191919";
  penna.beginPath();
  penna.moveTo(...punto(e));
  penna.lineTo(...punto(e));
  penna.stroke();
});
tela.addEventListener("pointermove", (e) => {
  if (!disegna) return;
  penna.lineTo(...punto(e));
  penna.stroke();
});
for (const fine of ["pointerup", "pointercancel"]) {
  tela.addEventListener(fine, () => { if (disegna) { disegna = false; riconosci(); } });
}
document.getElementById("pulisci").addEventListener("click", pulisci);
pulisci();
