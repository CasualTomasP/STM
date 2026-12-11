/* Scale the 1280x720 design to the window; the stage (#frame) grows by whatever aspect the window adds. */
(function () {
  "use strict";
  function fit() {
    const w = window.innerWidth, h = window.innerHeight;
    const s = Math.min(3, Math.max(0.5, Math.min(w / 1280, h / 720)));
    const st = document.documentElement.style;
    st.setProperty("--s", s);
    st.setProperty("--frame-w", Math.max(1280, Math.ceil(w / s)) + "px");
    st.setProperty("--frame-h", Math.max(720, Math.ceil(h / s)) + "px");
    window.STM = window.STM || {};
    window.STM.scale = s;
  }
  fit();
  window.addEventListener("resize", fit);
})();
