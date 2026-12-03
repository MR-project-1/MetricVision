// MetricVision project page: theme toggle, equations, figure lightbox, copy buttons, ablation bars on scroll.
document.documentElement.classList.add("js");

// Theme: follow the system until the toggle picks one; remember the pick if storage allows.
const root = document.documentElement;
document.querySelector(".theme-toggle").addEventListener("click", () => {
  const systemDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
  const current = root.dataset.theme || (systemDark ? "dark" : "light");
  const next = current === "dark" ? "light" : "dark";
  root.dataset.theme = next;
  try { localStorage.setItem("mv-theme", next); } catch (e) { /* private mode: not remembered */ }
});

// Equations (KaTeX is loaded with defer; without it the TeX source stays readable).
window.addEventListener("load", () => {
  if (window.renderMathInElement) {
    renderMathInElement(document.body, {
      delimiters: [{ left: "$$", right: "$$", display: true }, { left: "\\(", right: "\\)", display: false }],
      throwOnError: false,
    });
  }
});

// Click a figure to see it large.
const box = document.querySelector(".lightbox");
const boxImg = box.querySelector("img");
document.querySelectorAll("img.zoomable").forEach((img) => {
  img.addEventListener("click", () => {
    boxImg.src = img.src;
    boxImg.alt = img.alt;
    box.showModal();
  });
});
box.addEventListener("click", (event) => { if (event.target !== boxImg) box.close(); });

// Copy buttons on code blocks.
document.querySelectorAll(".code .copy").forEach((button) => {
  button.addEventListener("click", async () => {
    const text = button.parentElement.querySelector("code").innerText;
    try {
      await navigator.clipboard.writeText(text);
      button.textContent = "Copied";
    } catch (e) {
      button.textContent = "Select and copy";
    }
    setTimeout(() => { button.textContent = "Copy"; }, 1600);
  });
});

// Grow the ablation bars when they scroll into view.
const ladder = document.querySelector(".ladder");
if ("IntersectionObserver" in window) {
  new IntersectionObserver((entries, observer) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) { entry.target.classList.add("in"); observer.disconnect(); }
    });
  }, { threshold: 0.3 }).observe(ladder);
} else {
  ladder.classList.add("in");
}
