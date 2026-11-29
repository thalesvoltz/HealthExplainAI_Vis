/* Recolher/expandir cartões: um clique em .fold-btn alterna a classe .folded no cartão (.card) em que ele está. */
(function () {
  document.addEventListener("click", function (ev) {
    var btn = ev.target.closest && ev.target.closest(".fold-btn");
    if (!btn) return;
    var card = btn.closest(".card");
    if (!card) return;
    var recolhido = card.classList.toggle("folded");
    btn.setAttribute("aria-expanded", recolhido ? "false" : "true");
    btn.title = recolhido ? "Expandir" : "Recolher";
  });
})();
