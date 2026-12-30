/* The chapters under the video: a click goes to one, and the one that is playing is marked. */
const film = document.querySelector(".told video");
const chapters = [...document.querySelectorAll(".chapters button")];
for (const button of chapters)
  button.onclick = () => {
    film.currentTime = Number(button.dataset.at);
    film.play().catch(() => (film.controls = true));
  };
film.addEventListener("timeupdate", () => {
  const now = chapters.findLast((button) => Number(button.dataset.at) <= film.currentTime + 0.1);
  for (const button of chapters) button.toggleAttribute("aria-current", button === now);
});
