// Applies the saved theme before the first paint, so load it in <head> without defer. The key is sdr-web's: both sites
// share one address on GitHub Pages, so a theme chosen on one holds on the other.
(function () {
  try {
    var t = localStorage.getItem('sdr-web.theme');
    if (t === 'light' || t === 'dark') document.documentElement.setAttribute('data-theme', t);
  } catch (e) { /* storage blocked: follow the system */ }
})();
