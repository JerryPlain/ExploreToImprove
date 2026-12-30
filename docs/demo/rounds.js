// What each round changes: 200 test scenes of the study with five attempts in each. One dot is one scene.
import { reduced } from "./stage.js";

const $ = (id) => document.getElementById(id);

const ABOUT = {
  square: {
    start: "This policy was trained on 60 demonstrations. It solves many scenes only in some of its five attempts.",
    "round 1": "After the first round, twice as many scenes are solved in all five attempts. The pink ones, which are never solved, have not become fewer.",
    "round 2": "The second round brings much less. The motions of the policy have become more alike, so its retries differ less from its failures.",
    "round 3": "The third round brings hardly anything. The policy repeats reliably what it could already do, but it still fails in the scenes that it never solved.",
  },
  transport: {
    start: "This policy was trained on 300 demonstrations. It solves most scenes only in some of its five attempts.",
    "round 1": "After one round, more than twice as many scenes are always solved. On this task, the scenes that were never solved almost disappear, too.",
  },
};

export function rounds(tasks) {
  const grid = $("dots");
  const now = { task: "square", policy: "start", mine: false }; // mine: the visitor has chosen something
  const dots = Array.from({ length: 200 }, () => grid.appendChild(document.createElement("i")));

  function draw() {
    const { order, policies } = tasks[now.task];
    if (!policies[now.policy]) now.policy = "start";
    $("round").replaceChildren(
      ...Object.keys(policies).map((name) => {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = name[0].toUpperCase() + name.slice(1);
        button.classList.toggle("is-on", name === now.policy);
        button.addEventListener("click", () => (Object.assign(now, { policy: name, mine: true }), draw()));
        return button;
      }),
    );
    for (const button of $("task").children) button.classList.toggle("is-on", button.dataset.task === now.task);
    const { solved, average, trainings, apart } = policies[now.policy];
    const count = [0, 0, 0];
    order.forEach((scene, n) => {
      const times = solved[scene];
      count[times === 0 ? 0 : times === 5 ? 2 : 1]++;
      dots[n].dataset.times = times;
      dots[n].title = `solved ${times} of 5 times`;
    });
    ["never", "sometimes", "always"].forEach((name, k) => ($(name).textContent = count[k]));
    $("apart-line").hidden = !apart;
    $("apart").textContent = apart?.toFixed(1) ?? "";
    $("rate").textContent = average.solved.toFixed(0);
    $("lesson").textContent = ABOUT[now.task][now.policy];
    $("trainings").textContent = trainings > 1 ? `The policy was trained ${trainings} times on the same data. The success rate is the average, and the dots show the first training.` : "";
  }
  for (const button of $("task").children) button.addEventListener("click", () => (Object.assign(now, { task: button.dataset.task, mine: true }), draw()));
  draw();

  // while the dots are in view, they go from round to round by themselves until the visitor chooses one
  if (reduced) return;
  let timer = 0;
  const go = () => {
    if (now.mine) return clearInterval(timer);
    const names = Object.keys(tasks[now.task].policies);
    now.policy = names[(names.indexOf(now.policy) + 1) % names.length];
    draw();
  };
  new IntersectionObserver(
    ([entry]) => {
      clearInterval(timer);
      if (entry.isIntersecting && !now.mine) timer = setInterval(go, 2800);
    },
    { threshold: 0.6 },
  ).observe(grid);
}
