/* Lupa de ampliar: um clique em .zoom-btn abre as imagens do bloco .zoomable em tela cheia.
   Na tela cheia: clique na imagem alterna entre "caber na tela" e 2× isso (com rolagem);
   Esc, o botão X ou um clique no fundo fecham. Imagens sobrepostas (Grad-CAM) mantêm a opacidade. */
(function () {
  var overlay = null, aoRedimensionar = null;

  function fechar() {
    if (overlay) { overlay.remove(); overlay = null; document.body.style.overflow = ""; }
    if (aoRedimensionar) { window.removeEventListener("resize", aoRedimensionar); aoRedimensionar = null; }
  }

  function abrir(bloco) {
    var imgs = Array.prototype.filter.call(bloco.querySelectorAll("img"), function (im) {
      return im.getAttribute("src") && !im.closest(".zoom-btn") && getComputedStyle(im).display !== "none";
    });
    if (!imgs.length) return;
    fechar();
    overlay = document.createElement("div");
    overlay.className = "zoom-overlay";
    overlay.setAttribute("role", "dialog");
    overlay.setAttribute("aria-label", "Imagem ampliada");

    var palco = document.createElement("div");
    palco.className = "zoom-stage";
    // Bloco .zoom-lado: as imagens aparecem lado a lado (original e mapa), não sobrepostas.
    if (bloco.classList.contains("zoom-lado")) return abrirLado(imgs, palco);
    imgs.forEach(function (im, i) {
      var c = document.createElement("img");
      c.src = im.src;
      c.alt = im.alt || "";
      if (i > 0) { c.className = "zoom-layer"; c.style.opacity = im.style.opacity || getComputedStyle(im).opacity; }
      palco.appendChild(c);
    });
    // Tamanho: "caber na tela" (amplia imagens pequenas, como as radiografias) ou 2× isso, com rolagem.
    var base = palco.firstChild;
    function dimensionar() {
      if (!overlay || !base.naturalWidth) return;
      var cabe = Math.min((window.innerWidth - 48) / base.naturalWidth, (window.innerHeight - 96) / base.naturalHeight);
      var w = base.naturalWidth * cabe * (overlay.classList.contains("real") ? 2 : 1);
      base.style.width = w + "px";
      base.style.height = (w * base.naturalHeight / base.naturalWidth) + "px";
    }
    if (base.complete) setTimeout(dimensionar); else base.addEventListener("load", dimensionar);
    aoRedimensionar = dimensionar;
    window.addEventListener("resize", dimensionar);
    palco.addEventListener("click", function (e) { e.stopPropagation(); overlay.classList.toggle("real"); dimensionar(); });

    montar(palco);
  }

  function abrirLado(imgs, palco) {
    palco.classList.add("lado");
    var copias = imgs.map(function (im) {
      var c = document.createElement("img");
      c.src = im.src; c.alt = im.alt || "";
      palco.appendChild(c);
      return c;
    });
    function dimensionar() {
      if (!overlay) return;
      var n = copias.length, gap = 16 * (n - 1);
      copias.forEach(function (c) {
        if (!c.naturalWidth) return;
        var cabe = Math.min((window.innerWidth - 48 - gap) / (n * c.naturalWidth), (window.innerHeight - 96) / c.naturalHeight);
        var w = c.naturalWidth * cabe * (overlay.classList.contains("real") ? 2 : 1);
        c.style.width = w + "px"; c.style.height = (w * c.naturalHeight / c.naturalWidth) + "px";
      });
    }
    copias.forEach(function (c) { if (c.complete) setTimeout(dimensionar); else c.addEventListener("load", dimensionar); });
    aoRedimensionar = dimensionar;
    window.addEventListener("resize", dimensionar);
    palco.addEventListener("click", function (e) { e.stopPropagation(); overlay.classList.toggle("real"); dimensionar(); });
    montar(palco);
  }

  function montar(palco) {
    var x = document.createElement("button");
    x.type = "button"; x.className = "zoom-close"; x.textContent = "×";
    x.setAttribute("aria-label", "Fechar");
    x.addEventListener("click", fechar);

    var dica = document.createElement("p");
    dica.className = "zoom-hint";
    dica.textContent = "Clique na imagem para aproximar ou afastar · Esc para fechar";

    overlay.appendChild(palco); overlay.appendChild(x); overlay.appendChild(dica);
    overlay.addEventListener("click", function (e) { if (e.target === overlay) fechar(); });
    document.body.appendChild(overlay);
    document.body.style.overflow = "hidden";
    x.focus();
  }

  document.addEventListener("click", function (e) {
    var b = e.target.closest && e.target.closest(".zoom-btn");
    if (b) { e.preventDefault(); abrir(b.closest(".zoomable")); }
  });
  document.addEventListener("keydown", function (e) { if (e.key === "Escape") fechar(); });
})();
