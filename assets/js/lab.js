/*
 * Progressive extras for /lab/. The cards and their links are all in the
 * HTML (built from _data/projects.yml), so the page works without this
 * file. This adds:
 *   - closing a "More links" menu on Escape or a click elsewhere
 *   - the status-block clock and click-to-cycle readout
 *   - sound, off by default
 * The readout's scramble stops under prefers-reduced-motion.
 */
(function () {
  'use strict';

  var reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  var canHover = window.matchMedia('(hover: hover)').matches;

  /* ------------------------------------------------------------- sound */

  var SOUND_KEY = 'lab-sound';
  var soundOn = false;
  var audioCtx = null;
  try { soundOn = window.localStorage.getItem(SOUND_KEY) === 'on'; } catch (e) {}

  // Only ever called from a user gesture, so the context starts running.
  function ensureAudio() {
    if (!audioCtx) {
      var AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      audioCtx = new AC();
    }
    if (audioCtx.state === 'suspended') audioCtx.resume();
  }

  function playSound(type, index) {
    if (!soundOn || !audioCtx || audioCtx.state !== 'running') return;
    try {
      var now = audioCtx.currentTime;
      var osc = audioCtx.createOscillator();
      var gain = audioCtx.createGain();
      osc.connect(gain);
      gain.connect(audioCtx.destination);

      if (type === 'hover') {
        // Soft mechanical tap; pitch steps down by card
        var base = 500 - ((index || 0) * 80);
        osc.type = 'sine';
        osc.frequency.setValueAtTime(base * 1.5, now);
        osc.frequency.exponentialRampToValueAtTime(base, now + 0.015);
        gain.gain.setValueAtTime(0, now);
        gain.gain.linearRampToValueAtTime(0.04, now + 0.002);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.02);
        osc.start();
        osc.stop(now + 0.025);
      } else {
        // Deeper, chunky clack
        osc.type = 'square';
        osc.frequency.setValueAtTime(150, now);
        osc.frequency.exponentialRampToValueAtTime(80, now + 0.05);
        gain.gain.setValueAtTime(0.03, now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.05);
        osc.start();
        osc.stop(now + 0.05);
      }
    } catch (e) {}
  }

  var soundBtn = document.getElementById('sound-toggle');
  function renderSoundButton() {
    if (!soundBtn) return;
    soundBtn.setAttribute('aria-pressed', soundOn ? 'true' : 'false');
    var state = soundBtn.querySelector('[data-sound-state]');
    if (state) state.textContent = soundOn ? 'on' : 'off';
  }
  if (soundBtn) {
    soundBtn.hidden = false;
    renderSoundButton();
    soundBtn.addEventListener('click', function () {
      soundOn = !soundOn;
      try { window.localStorage.setItem(SOUND_KEY, soundOn ? 'on' : 'off'); } catch (e) {}
      if (soundOn) { ensureAudio(); playSound('click'); }
      renderSoundButton();
    });
  }

  // Sound remembered as on: wait for the visitor's first gesture before
  // creating the AudioContext.
  if (soundOn) {
    var unlock = function () {
      ensureAudio();
      window.removeEventListener('pointerdown', unlock, true);
      window.removeEventListener('keydown', unlock, true);
    };
    window.addEventListener('pointerdown', unlock, true);
    window.addEventListener('keydown', unlock, true);
  }

  /* ------------------------------------------------------------- cards */

  document.querySelectorAll('.project-card').forEach(function (card, i) {
    if (canHover) card.addEventListener('mouseenter', function () { playSound('hover', i % 6); });
    card.querySelectorAll('a, summary').forEach(function (el) {
      el.addEventListener('click', function () { playSound('click'); });
    });
  });

  /* ------------------------------------------------- "More links" menus */

  var menus = Array.prototype.slice.call(document.querySelectorAll('.project-card-more'));
  document.addEventListener('click', function (e) {
    menus.forEach(function (m) { if (m.open && !m.contains(e.target)) m.open = false; });
  });
  document.addEventListener('keydown', function (e) {
    if (e.key !== 'Escape') return;
    menus.forEach(function (m) {
      if (!m.open) return;
      var hadFocus = m.contains(document.activeElement);
      m.open = false;
      if (hadFocus) m.querySelector('summary').focus();
    });
  });

  /* ---------------------------------------------------- status block */

  var statusBlock = document.getElementById('status-block');
  var statusReadout = document.getElementById('status-readout');
  var STATUS_GLYPHS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/:.,+*=#';
  var SESSION_START = Date.now();
  var SCRAMBLE_MS = 420;
  function pad2(n) { return String(n).padStart(2, '0'); }

  var STATUS_PAGES = [
    function () {
      return [
        'LOC: TORONTO, CA',
        'SYS: PROTEINLOOP',
        'TIME: ' + new Date().toLocaleTimeString('en-GB', { timeZone: 'America/Toronto', hour12: false })
      ];
    },
    function () {
      var secs = Math.floor((Date.now() - SESSION_START) / 1000);
      return [
        'IDX: ' + statusBlock.getAttribute('data-projects') + ' PROJECTS',
        'RUN: ' + statusBlock.getAttribute('data-active') + ' ACTIVE',
        'SESS: ' + pad2(Math.floor(secs / 60)) + ':' + pad2(secs % 60)
      ];
    },
    function () {
      return ['ORG: UWATERLOO', 'DOM: COMPBIO / ML', 'NET: MURTO.CO'];
    }
  ];

  var statusPage = 0;
  var scrambleStart = 0;

  // Characters resolve left to right, so each line reads like it's decoding.
  function scrambleLine(line, prog) {
    var out = '';
    for (var i = 0; i < line.length; i++) {
      var ch = line[i];
      if (ch === ' ' || prog >= 0.25 + (i / line.length) * 0.75) out += ch;
      else out += STATUS_GLYPHS[Math.floor(Math.random() * STATUS_GLYPHS.length)];
    }
    return out;
  }

  function drawStatus() {
    if (!statusReadout) return;
    var elapsed = performance.now() - scrambleStart;
    var scrambling = !reduceMotion.matches && elapsed < SCRAMBLE_MS;
    var lines = STATUS_PAGES[statusPage]().map(function (l) {
      return scrambling ? scrambleLine(l, elapsed / SCRAMBLE_MS) : l;
    });
    // Block cursor on the last line; it blinks unless motion is reduced
    var cursorOn = reduceMotion.matches || Math.floor(Date.now() / 500) % 2 === 0;
    lines[lines.length - 1] += cursorOn ? '█' : ' ';
    statusReadout.textContent = lines.join('\n');
    if (scrambling) window.requestAnimationFrame(drawStatus);
  }

  if (statusBlock) {
    statusBlock.addEventListener('click', function () {
      playSound('click');
      statusPage = (statusPage + 1) % STATUS_PAGES.length;
      scrambleStart = performance.now();
      drawStatus();
    });
    if (canHover) statusBlock.addEventListener('mouseenter', function () { playSound('hover'); });
  }

  scrambleStart = performance.now();
  drawStatus();
  // Keeps the clock (and the cursor blink) current between scrambles
  window.setInterval(function () {
    if (document.visibilityState === 'visible' && performance.now() - scrambleStart >= SCRAMBLE_MS) drawStatus();
  }, 250);
})();
