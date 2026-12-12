(function () {
  'use strict';
  var button = document.getElementById('motion-toggle');
  if (!button) return;
  var preference = window.matchMedia('(prefers-reduced-motion: reduce)');
  var paused = false;
  try { paused = localStorage.getItem('background-paused') === 'true'; } catch (e) {}
  function update() {
    document.body.classList.toggle('motion-paused', paused || preference.matches);
    button.hidden = preference.matches;
    button.setAttribute('aria-pressed', String(paused));
    button.textContent = paused ? 'Play background' : 'Pause background';
  }
  button.addEventListener('click', function () {
    paused = !paused;
    try { localStorage.setItem('background-paused', String(paused)); } catch (e) {}
    update();
  });
  preference.addEventListener('change', update);
  document.addEventListener('visibilitychange', function () {
    document.body.classList.toggle('motion-paused', document.hidden || paused || preference.matches);
  });
  update();
})();
